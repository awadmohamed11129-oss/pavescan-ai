"""Peak resident memory per user-facing path, measured from outside the process.

`bench_startup.py` measures what an *import list* costs. That was the right
question in August, when the fear was that importing torch broke the ceiling.
It is the wrong question now: the app's demo path has been torch-free since
2026-08-23, and what actually decides whether the live app can be rebooted is
what one real inference does to RSS. Import cost is a rounding error next to it.

So this script runs the real thing. Each scenario is a fresh subprocess that
executes actual app code — a Streamlit page under `AppTest`, or a model load, or
a full ensemble inference — while the parent samples the child's RSS with psutil.

Two peaks are reported for every scenario and they are not the same number:

- `sampled_peak_mb` is what a 0.5 s poller sees. It is what an outside observer
  (a container's monitor, a platform's OOM watchdog on a slow loop) would see,
  and it under-reports anything shorter than the interval.
- `peak_mb` is the OS high-water mark, read inside the child at exit
  (`peak_wset` on Windows, `ru_maxrss` elsewhere). Nothing transient escapes it.

`peak_mb` is the number a ceiling has to be judged against; `sampled_peak_mb` is
reported next to it so the gap between "what a poller saw" and "what actually
happened" is visible rather than assumed. On the ensemble path that gap is the
whole story.

Run from the worktree root:

    ../../pavescan-ai/.venv/Scripts/python.exe scripts/bench_memory.py
    ... scripts/bench_memory.py --only inference --repeats 3
    ... scripts/bench_memory.py --out deploy/bench/mem-baseline-2026-09-03.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(
    os.environ.get("PAVESCAN_REPO", Path(__file__).resolve().parent.parent)
)
REPO_ROOT = REPO_ROOT.resolve()

SAMPLE_INTERVAL_S = 0.5

# The demo is pre-computed and committed; these six surfaces are what a visitor
# who never uploads anything actually touches, in the order the nav offers them.
DEMO_PAGES = [
    "app/dashboard.py",
    "app/pages/1_Route.py",
    "app/pages/2_Defects.py",
    "app/pages/3_Inspect.py",
    "app/pages/4_Report.py",
    "app/pages/6_Evidence.py",
]

# Absence of these on the demo path is the property the whole design rests on.
ML_MODULES = ("torch", "ultralytics", "onnxruntime")

_PREAMBLE = """
import json, os, sys, time
sys.path.insert(0, {root!r})
os.chdir({root!r})
import psutil
_P = psutil.Process()

def _rss_mb():
    return _P.memory_info().rss / 1048576.0

def _peak_mb():
    mi = _P.memory_info()
    v = getattr(mi, "peak_wset", None)
    if v is None:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        v = ru * (1 if sys.platform == "darwin" else 1024)
    return v / 1048576.0

_MARKS = []
def mark(name):
    _MARKS.append((name, round(_rss_mb(), 1), round(_peak_mb(), 1)))

def _report():
    print("BENCH_JSON " + json.dumps({{
        "peak_mb": round(_peak_mb(), 1),
        "steady_mb": round(_rss_mb(), 1),
        "marks": _MARKS,
        "ml_loaded": sorted(m for m in {ml!r} if m in sys.modules),
        "modules": len(sys.modules),
    }}))
"""

_APPTEST = """
import streamlit as _st
# AppTest runs one script at a time and never builds the multipage registry, so
# st.page_link raises KeyError('url_pathname') the moment the shared nav renders.
# That is a limitation of the test harness, not of the app: the same nav renders
# fine under a real server. Stubbing the link is the smallest thing that lets a
# page execute, and a nav link allocates nothing worth measuring.
_st.page_link = lambda *a, **k: None

def run_page(path, timeout=180):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(path, default_timeout=timeout)
    at.run()
    if at.exception:
        raise SystemExit("page %s raised: %r" % (path, at.exception[0].value))
    return at
"""


def _snippet(body: str) -> str:
    return (
        _PREAMBLE.format(root=str(REPO_ROOT), ml=ML_MODULES)
        + _APPTEST
        + "mark('start')\n"
        + body
        + "\n_report()\n"
    )


# Loading each model on its own is the only way to attribute the total. Doing it
# by subtraction from a combined run attributes allocator reuse to whichever
# model happened to be loaded second.
_MODEL_BODIES = {
    "model_seg_v2": "from ultralytics import YOLO; m = YOLO('models/pavescan_crack_seg_v2.pt'); mark('loaded')",
    "model_rdd_v1": "from ultralytics import YOLO; m = YOLO('models/pavescan_rdd2022.pt'); mark('loaded')",
    "model_rdd_v2": "from ultralytics import YOLO; m = YOLO('models/pavescan_rdd2022_v2.pt'); mark('loaded')",
    "model_roadseg": (
        "from src.detection.road_gating import _get_road_session; "
        "s = _get_road_session(); assert s is not None, 'road model did not load'; mark('loaded')"
    ),
    "model_shadow": (
        "from src.detection.judge_net import load_judge_weights; "
        "j = load_judge_weights('models/shadow_judge.pt'); mark('loaded')"
    ),
    "model_manhole": (
        "from src.detection.judge_net import load_judge_weights; "
        "j = load_judge_weights('models/manhole_judge.pt'); mark('loaded')"
    ),
}

SCENARIOS: dict[str, dict] = {
    "boot": {
        "what": "the app shell — dashboard.py rendered once, nothing clicked",
        "body": "run_page('app/dashboard.py'); mark('dashboard')",
    },
    "demo_walk": {
        "what": "a visitor browsing all six demo surfaces in one session, no upload",
        "body": "\n".join(
            f"run_page({p!r}); mark({p.split('/')[-1]!r})" for p in DEMO_PAGES
        ),
    },
    **{
        name: {"what": f"{name.replace('model_', '')} loaded alone", "body": body}
        for name, body in _MODEL_BODIES.items()
    },
    "ensemble_load": {
        "what": "every detector the default preset uses, loaded, no inference",
        "body": (
            "from src.detection.model import load_ensemble_models\n"
            "models, paths = load_ensemble_models('auto'); mark('yolo_ensemble')\n"
            "from src.detection.road_gating import _get_road_session\n"
            "_get_road_session(); mark('road_segformer')\n"
            "from src.detection.judge_net import load_judge_weights\n"
            "load_judge_weights('models/shadow_judge.pt'); "
            "load_judge_weights('models/manhole_judge.pt'); mark('judges')"
        ),
    },
    "inference": {
        "what": "the real Try-it-yourself path: browse the demo, then one photo at the app's own default preset",
        "body": (
            "\n".join(f"run_page({p!r})" for p in DEMO_PAGES)
            + "\nmark('demo_browsed')\n"
            "import cv2, numpy as np\n"
            "from src.detection.model import (classify_all_detections, "
            "load_ensemble_models, run_ensemble_inference)\n"
            "from src.detection.presets import DEFAULT_PRESET, DETECTION_PRESETS\n"
            "raw = cv2.imread(os.environ['BENCH_PHOTO'])\n"
            "assert raw is not None, 'bench photo did not decode'\n"
            "v = DETECTION_PRESETS[DEFAULT_PRESET]['values']\n"
            "models, paths = load_ensemble_models(v['ensemble_version']); mark('models_loaded')\n"
            "r = run_ensemble_inference(models, raw, confidence=v['confidence'], "
            "imgsz=v['imgsz'], augment=v['use_tta'], use_sahi=v['use_sahi'], "
            "sahi_slice_size=v['sahi_slice_size'], model_paths=paths, road_gating=True, "
            "flag_shadows=v['flag_shadows'], flag_manholes=v['flag_manholes'], "
            "flag_potholes=v['flag_potholes'])\n"
            "d = classify_all_detections(r['detections'], raw.shape); mark('inference_done')\n"
            "print('DETECTIONS %d on %dx%d' % (len(d), raw.shape[1], raw.shape[0]), "
            "file=sys.stderr)"
        ),
    },
}


def run_once(name: str, body: str, env: dict) -> dict:
    """Run one scenario in a fresh process, polling its RSS from out here."""
    import psutil

    code = _snippet(body)
    t0 = time.perf_counter()
    # Both streams go to files, never to a pipe. A Streamlit page emits pages of
    # deprecation warnings; with stderr on a PIPE the child fills the OS buffer
    # and blocks writing while this loop is still polling RSS, and the run hangs
    # forever with no output. Measured that deadlock before this line existed.
    logdir = REPO_ROOT / "deploy" / "bench" / "_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    out_f = logdir / f"{name}.out"
    err_f = logdir / f"{name}.err"
    with (
        open(out_f, "w", encoding="utf-8") as fo,
        open(err_f, "w", encoding="utf-8") as fe,
    ):
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            stdout=fo,
            stderr=fe,
            text=True,
            env=env,
        )
    watcher = psutil.Process(proc.pid)
    samples: list[float] = []
    while proc.poll() is None:
        # The whole tree, not just proc.pid: a venv's python.exe on Windows can
        # be a launcher that re-execs the real interpreter as a child, and
        # sampling only the parent then reports a flat ~4 MB for a process that
        # actually reached 700 MB. Measured that exact failure on the first run.
        try:
            rss = watcher.memory_info().rss
            for kid in watcher.children(recursive=True):
                try:
                    rss += kid.memory_info().rss
                except psutil.Error:
                    pass
            samples.append(rss / 1048576.0)
        except psutil.Error:
            break
        time.sleep(SAMPLE_INTERVAL_S)
    proc.wait()
    seconds = time.perf_counter() - t0
    out = out_f.read_text(encoding="utf-8", errors="replace")
    err = err_f.read_text(encoding="utf-8", errors="replace")

    payload = {}
    for line in out.splitlines():
        if line.startswith("BENCH_JSON "):
            payload = json.loads(line[len("BENCH_JSON ") :])
    if proc.returncode != 0 or not payload:
        return {
            "failed": True,
            "returncode": proc.returncode,
            "stderr": err.strip()[-1500:],
            "seconds": round(seconds, 2),
        }
    payload.update(
        {
            "failed": False,
            "seconds": round(seconds, 2),
            "sampled_peak_mb": round(max(samples), 1) if samples else None,
            "samples": len(samples),
            "note": err.strip()[-400:] or None,
        }
    )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="scenario names")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--photo",
        default=str(
            REPO_ROOT / "data" / "demo" / "samples" / "02_dashcam_pothole_manhole.jpg"
        ),
        help="photo fed to the inference scenario",
    )
    args = ap.parse_args()

    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), BENCH_PHOTO=args.photo)
    names = args.only or list(SCENARIOS)
    results: dict[str, dict] = {}
    for name in names:
        spec = SCENARIOS[name]
        runs = [run_once(name, spec["body"], env) for _ in range(args.repeats)]
        ok = [r for r in runs if not r["failed"]]
        best = max(ok, key=lambda r: r["peak_mb"]) if ok else runs[-1]
        best["what"] = spec["what"]
        best["repeats"] = args.repeats
        if ok:
            best["peak_mb_all"] = [r["peak_mb"] for r in ok]
        results[name] = best
        if best["failed"]:
            print(
                f"  {name:<16} FAILED rc={best['returncode']}: {best['stderr'][-300:]}"
            )
        else:
            print(
                f"  {name:<16} peak {best['peak_mb']:>7.1f} MB   "
                f"sampled {best['sampled_peak_mb'] or 0:>7.1f} MB   "
                f"steady {best['steady_mb']:>7.1f} MB   "
                f"{best['seconds']:>6.1f} s   ml={','.join(best['ml_loaded']) or 'none'}"
            )

    doc = {
        "label": args.label,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ref": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "sample_interval_s": SAMPLE_INTERVAL_S,
        "photo": args.photo,
        "results": results,
    }
    try:
        import torch

        doc["torch"] = torch.__version__
    except Exception:  # noqa: BLE001 — the version is nice to have, never required
        doc["torch"] = None

    if args.out:
        p = REPO_ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
