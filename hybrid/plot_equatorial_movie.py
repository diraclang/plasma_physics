"""Equatorial-plane (top-down) ion column density: montage + movie from chained run histories."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.colors import LogNorm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--lim", type=float, default=7.0, help="half-width of the x-y window")
    p.add_argument("--bins", type=int, default=180)
    p.add_argument("--every", type=int, default=2, help="use every Nth stored history frame in the movie")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--montage-times", nargs="+", type=float, default=[0, 12, 24, 36, 48, 60, 72, 84])
    p.add_argument("--out", type=str, default="hybrid/output/equatorial_density")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    edges = np.linspace(-args.lim, args.lim, args.bins + 1)
    times, maps = [], []
    for path in args.inputs:
        d = np.load(path, allow_pickle=False)
        t = d["t"]
        x = d["x"]
        for i in range(0, t.size, args.every):
            if times and t[i] <= times[-1] + 1e-9:
                continue
            h, _, _ = np.histogram2d(x[:, i, 0], x[:, i, 1], bins=[edges, edges])
            times.append(float(t[i]))
            maps.append(h.T.astype(np.float32))  # rows = y, cols = x
        del x
        print(f"{path}: frames so far {len(times)}, t up to {times[-1]:.1f}", flush=True)
    times = np.asarray(times)
    maps = np.asarray(maps)
    vmax = float(np.percentile(maps[maps > 0], 99.9))
    norm = LogNorm(vmin=1.0, vmax=vmax)
    ext = [-args.lim, args.lim, -args.lim, args.lim]
    ang = np.linspace(0, 2 * np.pi, 361)

    def decorate(ax, t):
        ax.plot(5.0 * np.cos(ang), 5.0 * np.sin(ang), color="cyan", lw=0.5, alpha=0.5)
        ax.plot(0, 0, marker="+", color="cyan", ms=6)
        ax.set_aspect("equal")
        ax.set_xlim(-args.lim, args.lim)
        ax.set_ylim(-args.lim, args.lim)
        ax.set_title(f"t = {t:5.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Montage.
    sel = [int(np.argmin(np.abs(times - tt))) for tt in args.montage_times]
    ncol = 4
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.5 * nrow), constrained_layout=True)
    for ax, i in zip(np.atleast_1d(axs).ravel(), sel, strict=False):
        im = ax.imshow(np.ma.masked_where(maps[i] < 1, maps[i]), origin="lower", extent=ext, cmap="magma", norm=norm)
        decorate(ax, times[i])
        ax.set_facecolor("black")
    for ax in np.atleast_1d(axs).ravel()[len(sel):]:
        ax.axis("off")
    fig.colorbar(im, ax=np.atleast_1d(axs).ravel().tolist(), shrink=0.7, label="ions per bin (column density, all z)")
    fig.suptitle("Equatorial view (x-y): ion column density.  Cyan circle: R = 5 (initial ring); + : dipole")
    fig.savefig(out.with_name(out.name + "_montage.png"), dpi=120)
    plt.close(fig)
    print("saved:", out.with_name(out.name + "_montage.png"))

    # Movie.
    fig, ax = plt.subplots(figsize=(6.6, 6.0), constrained_layout=True)
    im = ax.imshow(np.ma.masked_where(maps[0] < 1, maps[0]), origin="lower", extent=ext, cmap="magma", norm=norm)
    ax.set_facecolor("black")
    decorate(ax, times[0])
    fig.colorbar(im, ax=ax, shrink=0.8, label="ions per bin")
    if shutil.which("ffmpeg"):
        path = out.with_suffix(".mp4")
        writer = FFMpegWriter(fps=args.fps, bitrate=3000)
    else:
        path = out.with_suffix(".gif")
        writer = PillowWriter(fps=args.fps)
    with writer.saving(fig, str(path), dpi=110):
        for i in range(times.size):
            im.set_data(np.ma.masked_where(maps[i] < 1, maps[i]))
            ax.set_title(f"t = {times[i]:5.1f}")
            writer.grab_frame()
    print("saved:", path, f"({times.size} frames)")


if __name__ == "__main__":
    main()
