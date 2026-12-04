"""The in-browser compute app (app/browser_app.py) must stay a faithful subset of the server."""
import ast
import json
import os

import pytest
from fastapi.testclient import TestClient

from app import browser_app
from app.main import app as server_app

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def browser():
    return browser_app.create_app()


def _server_post_paths():
    return {p for p, ops in server_app.openapi()["paths"].items() if "post" in ops}


def test_every_browser_path_is_a_server_path(browser):
    paths = set(browser_app.post_paths(browser))
    assert paths, "the browser app serves nothing"
    assert paths <= _server_post_paths()


def test_prefixes_match_the_server(browser):
    """Each router is mounted where the server mounts it: the server serves exactly the same
    paths under that prefix from that router."""
    server = _server_post_paths()
    for module, prefix in browser_app.BROWSER_ROUTERS.items():
        mine = {p for p in browser_app.post_paths(browser_app.create_app({module: prefix}))}
        assert mine, module
        assert mine <= server, f"{module} mounted at {prefix} doesn't match the server"


def test_server_only_paths_exist_and_are_excluded(browser):
    for path in browser_app.SERVER_ONLY:
        assert path in browser_app.post_paths(browser)
        assert path not in browser_app.browser_paths(browser)


def test_shipped_files_cover_every_app_import():
    """Every `app.*` module a shipped file imports (at the top or inside a function) is shipped
    too, or the browser fails with ModuleNotFoundError only when that code path runs."""
    shipped = set(browser_app.source_files())
    for rel in shipped:
        with open(os.path.join(BACKEND, rel), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app"):
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names if a.name.startswith("app")]
            for name in names:
                target = name.replace(".", "/")
                if name == "app.routers":
                    continue  # the package itself; the browser writes an empty __init__
                assert f"{target}.py" in shipped or f"{target}/__init__.py" in shipped, \
                    f"{rel} imports {name}, which isn't in browser_app.source_files()"


def test_in_process_call_matches_the_server(browser):
    import asyncio
    body = {"group1": [5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3], "group2": [6.5, 6.1, 7.0, 6.8, 7.2, 6.4, 6.9]}
    status, raw = asyncio.run(browser_app.call(browser, "/api/stats/t-test", json.dumps(body).encode()))
    expected = TestClient(server_app).post("/api/stats/t-test", json=body)
    assert status == expected.status_code == 200
    assert json.loads(raw) == expected.json()


def test_validation_errors_match_the_server(browser):
    import asyncio
    status, raw = asyncio.run(browser_app.call(browser, "/api/stats/t-test", b'{"group1": "x"}'))
    expected = TestClient(server_app).post("/api/stats/t-test", json={"group1": "x"})
    assert status == expected.status_code == 422
    assert json.loads(raw) == expected.json()


def test_committed_manifest_is_current():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "export_browser_manifest", os.path.join(BACKEND, "scripts", "export_browser_manifest.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(mod.MANIFEST, encoding="utf-8") as f:
        committed = f.read()
    assert committed == mod.render(mod.build()), \
        "psystat-app/browser-compute.manifest.json is stale: run scripts/export_browser_manifest.py"
