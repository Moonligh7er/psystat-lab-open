"""Build the server-side half of the Pyodide parity check.

For every POST path the in-browser app serves (app.browser_app), collect request bodies and
record the server's answer (status + JSON) into cases.json:
  * the exact requests the golden-number validation suite makes (tests/validation/), and
  * schema-generated bodies (scripts/smoke_all_endpoints.py's generator) with several seeds.
parity.mjs then replays every case inside Pyodide and compares.

Run from backend/:  venv/Scripts/python.exe scripts/pyodide_parity/make_cases.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)
os.environ.setdefault("RATE_LIMIT_AUTH", "1000000")
os.environ.setdefault("RATE_LIMIT_UNAUTH", "1000000")
os.environ.setdefault("RATE_LIMIT_DB", os.path.join(tempfile.gettempdir(), "psystat_parity_rate.db"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.browser_app import browser_paths, create_app, source_files  # noqa: E402
from app.main import app as server_app  # noqa: E402

BROWSER_PATHS = set(browser_paths(create_app()))
SEEDS = (0, 1, 2)


def validation_requests() -> list[tuple[str, object]]:
    """The requests the validation suite sends to browser-capable paths."""
    recorded = []
    original = TestClient.post

    def recording_post(self, url, *args, **kwargs):
        if url in BROWSER_PATHS and "json" in kwargs:
            recorded.append((url, kwargs["json"]))
        return original(self, url, *args, **kwargs)

    TestClient.post = recording_post
    try:
        code = pytest.main(["-q", "-p", "no:cacheprovider", "tests/validation"])
    finally:
        TestClient.post = original
    if code != 0:
        raise SystemExit(f"validation suite failed ({code}); fix it before checking parity")
    # The suite's report is a side effect of running it; keep the committed copy unchanged.
    os.system("git checkout -- validation-results.json")
    return recorded


def generated_requests() -> list[tuple[str, object]]:
    spec = importlib.util.spec_from_file_location("smoke", os.path.join(BACKEND, "scripts", "smoke_all_endpoints.py"))
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    out = []
    for seed in SEEDS:
        smoke.rng = np.random.default_rng(seed)
        for path in sorted(BROWSER_PATHS):
            op = smoke.spec["paths"].get(path, {}).get("post")
            if not op:
                continue
            sch = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
            out.append((path, smoke.gen(sch) if sch else None))
    return out


def main():
    client = TestClient(server_app, raise_server_exceptions=False)
    cases = []
    sys.path.insert(0, HERE)
    from extra_cases import EXTRA
    extra = [(p, b) for p, bodies in EXTRA.items() if p in BROWSER_PATHS for b in bodies]
    for source, reqs in (("validation", validation_requests()), ("generated", generated_requests()),
                         ("hand-written", extra)):
        for path, body in reqs:
            r = client.post(path, json=body)
            try:
                expected = r.json()
            except ValueError:
                expected = r.text
            cases.append({"source": source, "path": path, "body": body,
                          "status": r.status_code, "expected": expected})
    with open(os.path.join(HERE, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f)
    with open(os.path.join(HERE, "files.json"), "w", encoding="utf-8") as f:
        json.dump(source_files(), f)
    ok = sum(c["status"] == 200 for c in cases)
    print(f"{len(cases)} cases ({ok} with status 200) over {len(BROWSER_PATHS)} browser paths")
    missing = sorted(BROWSER_PATHS - {c["path"] for c in cases if c["status"] == 200})
    if missing:
        print(f"{len(missing)} paths have no successful case yet:")
        for p in missing:
            print("  ", p)


if __name__ == "__main__":
    main()
