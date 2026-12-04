// Pyodide parity check: does the in-browser app (app/browser_app.py running in Pyodide)
// give the same answers as the server?
//
//   cd backend
//   venv/Scripts/python.exe scripts/pyodide_parity/make_cases.py     # server answers -> cases.json
//   cd scripts/pyodide_parity && npm ci && node parity.mjs           # replay in Pyodide -> report.json
//
// Same Pyodide version and package set as the web app (psystat-app/services/browserCompute.ts).
// Exit code 1 if any case differs beyond the tolerance.
import { loadPyodide } from 'pyodide';
import { readFileSync, writeFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';

const HERE = dirname(fileURLToPath(import.meta.url));
const BACKEND = join(HERE, '..', '..');
export const PACKAGES = ['numpy', 'scipy', 'statsmodels', 'fastapi'];

const cases = readFileSync(join(HERE, 'cases.json'), 'utf8');
const t0 = Date.now();
const py = await loadPyodide();
await py.loadPackage(PACKAGES, { messageCallback: () => {} });
const tLoad = Date.now() - t0;

// The same files the web app ships (app.browser_app.source_files()).
py.FS.mkdirTree('/psystat/app/routers');
const listing = JSON.parse(readFileSync(join(HERE, 'files.json'), 'utf8'));
for (const rel of listing) py.FS.writeFile(`/psystat/${rel}`, readFileSync(join(BACKEND, rel), 'utf8'));
py.FS.writeFile('/psystat/app/routers/__init__.py', '');

py.globals.set('CASES_JSON', cases);
const report = await py.runPythonAsync(`
import json, math, sys, time
sys.path.insert(0, '/psystat')
import numpy, scipy, statsmodels, pandas
from app.browser_app import create_app, call

RTOL, ATOL = 1e-9, 1e-12          # "identical" up to floating-point noise
LOOSE = 1e-6                       # reported separately: iterative/optimised results

def worst(a, b, path='$'):
    """(max relative difference, where, structural mismatch or None)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return (math.inf, path, f"keys differ: {sorted(set(a) ^ set(b))[:5]}")
        out = (0.0, path, None)
        for k in a:
            r = worst(a[k], b[k], f"{path}.{k}")
            if r[2] or r[0] > out[0]:
                out = r
                if r[2]:
                    return r
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return (math.inf, path, f"length {len(a)} vs {len(b)}")
        out = (0.0, path, None)
        for i, (x, y) in enumerate(zip(a, b)):
            r = worst(x, y, f"{path}[{i}]")
            if r[2] or r[0] > out[0]:
                out = r
                if r[2]:
                    return r
        return out
    if isinstance(a, bool) or isinstance(b, bool):
        return (0.0, path, None) if a == b else (math.inf, path, f"{a!r} vs {b!r}")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(a - b)
        if d <= ATOL:
            return (0.0, path, None)
        return (d / max(abs(b), ATOL), path, None)
    if a == b:
        return (0.0, path, None)
    return (math.inf, path, f"{str(a)[:60]!r} vs {str(b)[:60]!r}")

async def run():
    app = create_app()
    rows = []
    for c in json.loads(CASES_JSON):
        t = time.perf_counter()
        status, body = await call(app, c["path"], json.dumps(c["body"]).encode())
        ms = (time.perf_counter() - t) * 1000
        try:
            got = json.loads(body)
        except ValueError:
            got = body.decode(errors="replace")
        if status != c["status"]:
            rows.append({**{k: c[k] for k in ("path", "source", "status")}, "got_status": status,
                         "verdict": "fail", "why": f"status {status} vs {c['status']}: {str(got)[:120]}", "ms": ms})
            continue
        if status >= 500:   # both crashed: the messages differ by design
            rows.append({"path": c["path"], "source": c["source"], "status": status, "verdict": "same", "rel": 0, "ms": ms})
            continue
        rel, where, why = worst(got, c["expected"])
        verdict = "fail" if why or rel > LOOSE else ("same" if rel <= RTOL else "close")
        rows.append({"path": c["path"], "source": c["source"], "status": status, "verdict": verdict,
                     "rel": None if rel == math.inf else rel, "where": where, "why": why, "ms": ms})
    return rows

rows = await run()
json.dumps({"versions": {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "pandas": pandas.__version__}, "rows": rows})
`);
const out = JSON.parse(report);
out.load_ms = tLoad;
writeFileSync(join(HERE, 'report.json'), JSON.stringify(out, null, 1));

const by = (v) => out.rows.filter((r) => r.verdict === v);
console.log(`Pyodide ${py.version}: ${JSON.stringify(out.versions)} (loaded in ${(tLoad / 1000).toFixed(1)} s)`);
console.log(`${out.rows.length} cases: ${by('same').length} identical, ${by('close').length} within ${1e-6}, ${by('fail').length} different`);
for (const r of by('close')) console.log(`  close  ${r.path} [${r.source}] rel=${r.rel.toExponential(2)} at ${r.where}`);
for (const r of by('fail')) console.log(`  FAIL   ${r.path} [${r.source}] ${r.why || `rel=${r.rel} at ${r.where}`}`);
const slow = [...out.rows].sort((a, b) => b.ms - a.ms).slice(0, 3);
console.log('slowest:', slow.map((r) => `${r.path} ${r.ms.toFixed(0)} ms`).join(', '));
process.exit(by('fail').length ? 1 : 0);
