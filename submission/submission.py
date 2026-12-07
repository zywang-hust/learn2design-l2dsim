"""Learn2Design 2026 submission: the l2d-work pipeline (pools -> scale-aware Adam halving -> trust-region Newton).

The pipeline and the refiner are scripts (experiments/pipeline.py, the refiner named in config.json). They run in
this process via runpy, not as subprocesses: the evaluator's JAX client has usually preallocated most of the GPU
before optimize() is called, and a child process would only get what is left. pipeline.py starts the refiner with
subprocess.run; that one call is redirected to runpy as well.

Only the handed Objective scores anything. The simulator in l2dsim/ is our own implementation used as a surrogate;
every point that should count (halving endpoints, refiner results) is logged with objective.value(). A watcher
thread logs the halving endpoints as soon as they exist, so a later failure still leaves feasible entries.
"""
import json, os, runpy, subprocess, sys, threading, time, traceback

import numpy as np
from dfbench import OptimizationAlgorithm

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(ROOT, "config.json")))
TID = "_live"


def _say(*s):
    print("[l2d]", *s, flush=True)


class L2DPipeline(OptimizationAlgorithm):
    algorithm_str = "l2d_pipeline"

    def __init__(self) -> None:
        pass

    def optimize(self, objective, random_seed=None, **kwargs):
        obj = objective
        self.prepare(obj, unbounded=False, random_seed=random_seed)
        lo, hi = (np.asarray(b, float) for b in obj.bounds)
        pairs = json.loads(json.dumps(obj.optimization_pairs, default=list))
        props = [p[1] if not isinstance(p[0], (list, tuple)) else p[0][1] for p in pairs]
        PI = np.array([i for i, p in enumerate(props) if p == "power"], int)
        os.makedirs(f"{ROOT}/data/specs", exist_ok=True)
        run_dir = f"{ROOT}/runtime/live"
        os.makedirs(run_dir, exist_ok=True)
        json.dump(dict(id=TID, problem_spec=obj.problem_spec, pairs=pairs, bounds=[lo.tolist(), hi.tolist()]),
                  open(f"{ROOT}/data/specs/{TID}.json", "w"))
        obj.warmup_value()
        obj.start_logging()
        t0 = time.time()
        budget = float(obj.max_time) if obj.max_time else float(CFG.get("budget", 14400))

        lock = threading.Lock()
        best = dict(v=np.inf, n=0, seen=set())

        def log_x(x, tag):
            x = np.clip(np.asarray(x, float), lo, hi)
            key = x.tobytes()
            with lock:
                if key in best["seen"] or obj.budget_exceeded:
                    return None
                best["seen"].add(key)
                v = float(obj.value(x))
                best["n"] += 1
                feas = obj.is_feasible_history[-1] if getattr(obj, "is_feasible_history", None) else None
                if feas and v < best["v"]:
                    best["v"] = v
                _say(f"{time.time() - t0:7.1f}s logged {tag}: {v:.5f} feasible {feas}")
                return v, feas

        out = f"{run_dir}/{TID}.json"
        starts, tro = out.replace(".json", ".starts.json"), out.replace(".json", ".tr.json")
        stop = threading.Event()

        def watch():                          # the refiner rewrites its .tr.json at checkpoints: log what is new
            seen = {}
            while not stop.wait(60):
                for f in (starts, tro):
                    try:
                        mt = os.path.getmtime(f)
                        if seen.get(f) == mt:
                            continue
                        J = json.load(open(f))
                    except Exception:
                        continue          # missing or still being written
                    seen[f] = mt
                    if "xs" in J:
                        cand = list(enumerate(J["xs"]))
                    else:                     # hop archives grow to hundreds of entries: log only what beats the best
                        S_ = [(s.get("final_plain"), i, s["x"]) for i, s in enumerate(J.get("starts", []))
                              if s.get("x") is not None and s.get("final_plain") is not None and s["final_plain"] < best["v"] - 1e-7]
                        cand = [(i, x) for _, i, x in sorted(S_)[:3]]
                    for i, x in cand:
                        log_x(x, f"{os.path.basename(f)}#{i}")

        th = threading.Thread(target=watch, daemon=True)
        th.start()

        real_run = subprocess.run

        def run_script(path, args):
            argv = sys.argv
            sys.argv = [path] + list(args)
            try:
                runpy.run_path(path, run_name="__main__")
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise
            finally:
                sys.argv = argv

        def redirect(cmd, *a, **k):            # pipeline.py -> refiner: [python, -u, script, args...]
            if isinstance(cmd, list) and len(cmd) > 2 and cmd[1] == "-u" and str(cmd[2]).endswith(".py"):
                run_script(cmd[2], cmd[3:])
                return subprocess.CompletedProcess(cmd, 0)
            return real_run(cmd, *a, **k)

        rem = budget - (time.time() - t0) - float(CFG.get("reserve", 90))
        args = [TID, "--budget", f"{rem:.0f}", "--out", out, "--tr-script", CFG["tr_script"],
                "--tr-args", " ".join(CFG["tr_args"])] + CFG.get("pipeline_args", [])
        _say(f"pipeline budget {rem:.0f}s: {args}")
        def body():
            try:
                run_script(f"{ROOT}/pipeline/pipeline.py", args)
            except BaseException:
                _say("pipeline failed:\n" + traceback.format_exc())

        # the pipeline runs in a daemon thread so a hang cannot hold optimize() past the budget
        subprocess.run = redirect
        pt = threading.Thread(target=body, daemon=True)
        pt.start()
        pt.join(timeout=max(0.0, budget - (time.time() - t0) - 30))
        if pt.is_alive():
            _say("pipeline still running at the budget: logging what exists and returning")
        subprocess.run = real_run
        stop.set()
        th.join(timeout=60)

        # final results: the pipeline's best, every refiner start, then the halving endpoints if not logged yet
        xs = []
        for f in (out, tro, starts):
            try:
                J = json.load(open(f))
            except Exception:
                continue
            if J.get("x") is not None:
                xs.append(("final", J["x"]))
            S_ = sorted((s.get("final_plain") if s.get("final_plain") is not None else np.inf, i, s["x"])
                        for i, s in enumerate(J.get("starts", [])) if s.get("x") is not None)
            xs += [(f"start{i}", x) for _, i, x in S_[:10]]
            xs += [(f"halving{i}", x) for i, x in enumerate(J.get("xs", []))]
        for tag, x in xs:
            log_x(x, tag)
        # nothing feasible: scale the lasers down until the best candidate is feasible
        if not np.isfinite(best["v"]) and xs and len(PI):
            x = np.clip(np.asarray(xs[0][1], float), lo, hi)
            for k in range(1, 200):
                if obj.budget_exceeded:
                    break
                y = x.copy()
                y[PI] *= 0.97 ** k
                r = log_x(y, f"rescale{k}")
                if r and r[1]:
                    break
        _say(f"done: {best['n']} logged, best feasible {best['v']:.5f}, {time.time() - t0:.0f}s")
