"""Assemble the submission ZIP from this tree.

  python submission/build.py [--out dist/l2d.zip] [--lib data/donors/l2dsim-donors-11569.npz] [--config submission/config.json]

Root of the archive: submission.py, requirements.txt, config.json; plus the runtime code (l2dsim with the compiled .so
files, l2dopt, the pipeline scripts) and the donor library. Nothing that imports differometor goes in.
"""
import argparse, json, os, zipfile

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=f"{W}/dist/l2d.zip")
ap.add_argument("--lib", default="data/donors/l2dsim-donors-11569.npz")
ap.add_argument("--config", default="submission/config.json")
a = ap.parse_args()
cfg = json.load(open(os.path.join(W, a.config)))
files = {"submission.py": "submission/submission.py", "requirements.txt": "submission/requirements.txt",
         "config.json": a.config, "data/donors/l2dsim-donors-11569.npz": a.lib}
for f in ("__init__.py", "pipeline.py", "probe.py", os.path.basename(cfg["tr_script"])):
    files[f"pipeline/{f}"] = f"pipeline/{f}"
for pkg in ("l2dsim", "l2dopt"):
    for d, _, fs in os.walk(f"{W}/{pkg}"):
        if "__pycache__" in d:
            continue
        for f in fs:
            if f.startswith("test_") or f.endswith((".log", ".tmp", ".pyc")):
                continue
            p = os.path.relpath(os.path.join(d, f), W)
            files[p] = p
for arc, src in files.items():
    txt = open(os.path.join(W, src), "rb").read()
    if src.endswith(".py") and b"differometor" in txt and b"import differometor" in txt:
        raise SystemExit(f"{src} imports differometor")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, src in sorted(files.items()):
        z.write(os.path.join(W, src), arc)
print(f"{a.out}: {len(files)} files, {os.path.getsize(a.out) / 2**20:.1f} MiB")
