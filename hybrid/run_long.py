"""Resumable long-run driver for the hybrid solver.

Runs a long simulation as a chain of fixed-length segments.  After each segment the solver
writes its (thinned) history output and then the full final state (all particles, 3D dB,
time, adiabatic n_ref) atomically to <prefix>_state.npz.  If the driver or the machine dies,
re-running the same command resumes from the last completed segment (at most one segment
of work is lost).

Example:
  python hybrid/run_long.py --prefix hybrid/output/long/ring --total-time 600 --segment-time 12 \
      -- --self-consistent --evolve-magnetic --with-hall --hall-consistent --mimetic-faraday \
         --electron-closure adiabatic --adiabatic-n-ref 8644 --ledger --dt 0.001 --n 200000 ...

Everything after `--` is passed to run_dipole_ensemble.py; the driver adds --steps, --output,
--restart-state and --state-out itself.  Do not pass those.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SOLVER = Path(__file__).with_name("run_dipole_ensemble.py")
FORBIDDEN = ("--steps", "--output", "--restart-state", "--restart-input", "--state-out")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", required=True, help="Output prefix; files <prefix>_segNNNN.npz and <prefix>_state.npz")
    p.add_argument("--total-time", type=float, required=True, help="Total simulated time (code units)")
    p.add_argument("--segment-time", type=float, default=12.0, help="Time per segment (code units)")
    p.add_argument("--dt", type=float, default=None, help="Time step (default: read --dt from the solver arguments)")
    p.add_argument("--max-segments", type=int, default=0, help="Stop after this many segments in this invocation (0 = no limit)")
    p.add_argument("solver_args", nargs=argparse.REMAINDER)
    args = p.parse_args()

    sargs = [a for a in args.solver_args if a != "--"] if args.solver_args and args.solver_args[0] == "--" else args.solver_args
    bad = [a for a in sargs if a in FORBIDDEN]
    if bad:
        sys.exit(f"do not pass {bad}; the driver manages them")
    dt = args.dt
    if dt is None:
        dt = float(sargs[sargs.index("--dt") + 1]) if "--dt" in sargs else 1e-3
    if "--dt" not in sargs:
        sargs += ["--dt", str(dt)]

    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    state = prefix.with_name(prefix.name + "_state.npz")
    manifest = prefix.with_name(prefix.name + "_manifest.jsonl")
    for stale in prefix.parent.glob(prefix.name + "*.tmp.npz"):
        stale.unlink()  # leftovers of an interrupted write

    done = 0
    while True:
        t_now = float(np.load(state)["time"]) if state.exists() else 0.0
        if t_now >= args.total_time - 0.5 * dt:
            print(f"finished: t = {t_now:.3f} >= {args.total_time}", flush=True)
            return
        if args.max_segments and done >= args.max_segments:
            print(f"stopping after {done} segment(s); t = {t_now:.3f}", flush=True)
            return
        seg = int(round(t_now / args.segment_time))
        seg_time = min(args.segment_time, args.total_time - t_now)
        steps = int(round(seg_time / dt))
        out = prefix.with_name(f"{prefix.name}_seg{seg:04d}.npz")
        cmd = [sys.executable, str(SOLVER), *sargs, "--steps", str(steps), "--output", str(out), "--state-out", str(state)]
        if state.exists():
            cmd += ["--restart-state", str(state)]
        print(f"[segment {seg}] t = {t_now:.3f} -> {t_now + steps * dt:.3f}  ({steps} steps)", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            print(r.stdout[-1500:])
            print(r.stderr[-2500:])
            sys.exit(f"segment {seg} failed (exit {r.returncode}); re-run the same command to resume from t = {t_now:.3f}")
        t_end = float(np.load(state)["time"])
        with manifest.open("a") as f:
            f.write(json.dumps({"segment": seg, "t_start": t_now, "t_end": t_end, "output": out.name, "wall_s": round(wall, 1)}) + "\n")
        print(f"[segment {seg}] done in {wall:.0f} s", flush=True)
        done += 1


if __name__ == "__main__":
    main()
