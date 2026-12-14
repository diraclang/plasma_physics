"""Tracer-ion movie from the resumable long-run segments: top view (coloured by
dipole L), top view highlighting the ions that end at large L, and edge-on side view."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="hybrid/output/ring200k_adiabatic_long")
    p.add_argument("--early", nargs="*", default=[
        f"hybrid/output/ring200k_w02_3D_fresh_adiabatic{n}.npz" for n in ("", "_c2", "_c3", "_c4")],
        help="full-ion history files covering t = 0..84 (thinned to the tracer set)")
    p.add_argument("--tracer-stride", type=int, default=10)
    p.add_argument("--t-start", type=float, default=0.0)
    p.add_argument("--t-end", type=float, default=1200.0)
    p.add_argument("--first-seg-index", type=int, default=7)
    p.add_argument("--n-segs", type=int, default=93)
    p.add_argument("--late-prefix", default="hybrid/output/ring200k_adiabatic_dt0005",
                   help="prefix of the continuation run (segments numbered after the first run)")
    p.add_argument("--late-first-index", type=int, default=100)
    p.add_argument("--n-late", type=int, default=50)
    p.add_argument("--frame-dt", type=float, default=2.0, help="time between movie frames")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--highlight-L", type=float, default=6.0)
    p.add_argument("--L-max", type=float, default=7.0, help="upper end of the colour scale")
    p.add_argument("--lim", type=float, default=8.0, help="half-width of the x-y and x-z windows")
    p.add_argument("--out", default="hybrid/output/particles_top_side_0_1200.mp4")
    return p.parse_args()


def load_frames(a):
    files = list(a.early) + [f"{a.prefix}_seg{k:04d}.npz" for k in range(a.first_seg_index, a.first_seg_index + a.n_segs)]
    files += [f"{a.late_prefix}_seg{k:04d}.npz" for k in range(a.late_first_index, a.late_first_index + a.n_late)]
    ts, xs = [], []
    next_t = a.t_start
    for path in files:
        if not Path(path).exists():
            continue
        d = np.load(path)
        t = d["t"]
        if t[-1] < next_t - 1e-9 or t[0] > a.t_end + 1e-9:
            continue
        idx = [i for i in range(t.size) if t[i] >= next_t - 1e-6 and t[i] <= a.t_end + 1e-9
               and (not ts or t[i] > ts[-1] + 1e-9)
               and abs((t[i] - a.t_start) / a.frame_dt - round((t[i] - a.t_start) / a.frame_dt)) < 1e-6]
        if not idx:
            continue
        x = d["x"]
        if x.shape[0] > 20000 * 2:
            x = x[:: a.tracer_stride]
        for i in idx:
            ts.append(float(t[i]))
            xs.append(np.ascontiguousarray(x[:, i, :], dtype=np.float32))
        print(f"{Path(path).name}: {len(idx)} frames, up to t = {ts[-1]:.1f}", flush=True)
        del x
    return np.array(ts), xs


def main() -> None:
    a = parse_args()
    ts, xs = load_frames(a)
    print(f"{len(xs)} frames, t = {ts[0]:.1f} .. {ts[-1]:.1f}, {xs[0].shape[0]} tracers")

    def Lof(x):
        rho2 = np.maximum(x[:, 0] ** 2 + x[:, 1] ** 2, 1e-12)
        return (x ** 2).sum(1) ** 1.5 / rho2

    xe = xs[-1]
    hi = (Lof(xe) > a.highlight_L) & ((xe ** 2).sum(1) > 1.0)
    print(f"highlighted ions (L > {a.highlight_L} at t = {ts[-1]:.0f}): {hi.sum()}")

    fig, axs = plt.subplots(1, 3, figsize=(21, 7.2), constrained_layout=True)
    kw = dict(s=1.0, linewidths=0, rasterized=True)
    x0 = xs[0]
    sc1 = axs[0].scatter(x0[:, 0], x0[:, 1], c=np.clip(Lof(x0), 4, a.L_max), cmap="turbo", vmin=4, vmax=a.L_max, alpha=0.5, **kw)
    sc2g = axs[1].scatter(x0[~hi, 0], x0[~hi, 1], c="0.75", alpha=0.35, **kw)
    sc2h = axs[1].scatter(x0[hi, 0], x0[hi, 1], c="crimson", alpha=0.9, **kw)
    sc3 = axs[2].scatter(x0[:, 0], x0[:, 2], c=np.clip(Lof(x0), 4, a.L_max), cmap="turbo", vmin=4, vmax=a.L_max, alpha=0.5, **kw)
    for ax in axs[:2]:
        ax.set_xlim(-a.lim, a.lim); ax.set_ylim(-a.lim, a.lim); ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.plot(0, 0, "k+", ms=10)
    axs[2].set_xlim(-a.lim, a.lim); axs[2].set_ylim(-a.lim / 2, a.lim / 2); axs[2].set_aspect("equal")
    axs[2].set_xlabel("x"); axs[2].set_ylabel("z"); axs[2].axhline(0, color="k", lw=0.4)
    axs[0].set_title("Top view, colour = dipole L")
    axs[1].set_title(f"Top view: ions with L > {a.highlight_L:g} at t = {ts[-1]:.0f} in red")
    axs[2].set_title("Side view (edge-on)")
    cb = fig.colorbar(sc1, ax=axs[2], shrink=0.7, label=f"dipole L (clipped 4-{a.L_max:g})")
    title = fig.suptitle("", fontsize=15)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=a.fps, bitrate=6000)
    with writer.saving(fig, a.out, dpi=80):
        for t, x in zip(ts, xs):
            L = np.clip(Lof(x), 4, a.L_max)
            sc1.set_offsets(x[:, :2]); sc1.set_array(L)
            sc2g.set_offsets(x[~hi, :2]); sc2h.set_offsets(x[hi, :2])
            sc3.set_offsets(x[:, [0, 2]]); sc3.set_array(L)
            rho = np.hypot(x[:, 0], x[:, 1]); ring = (rho > 3.0) & (rho < 10.0) & (np.abs(x[:, 2]) < 3.0)
            ph = np.arctan2(x[ring, 1], x[ring, 0])
            amp = {m: 2.0 * abs(np.mean(np.exp(1j * m * ph))) for m in (2, 4)}
            title.set_text(f"t = {t:.0f}     azimuthal density amplitude (tracers):  m=2: {amp[2]:.2f}   m=4: {amp[4]:.2f}")
            writer.grab_frame()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
