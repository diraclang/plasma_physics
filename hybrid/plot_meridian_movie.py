"""Meridian-plane movie (ion density + total B field lines) over several chained runs.

Each input NPZ must hold the self-consistent snapshots (snap_n, snap_br, snap_bz, snap_t_idx,
r_grid, z_grid) and, optionally, the energy ledger (led_K, led_UB, led_Uth) used for the label.
"""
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
    p.add_argument("--inputs", nargs="+", required=True, help="NPZ files in time order")
    p.add_argument("--time0", nargs="+", type=float, required=True, help="Start time of each input")
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--every", type=int, default=10, help="Use every Nth stored snapshot")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--x-max", type=float, default=7.5)
    p.add_argument("--z-max", type=float, default=3.5)
    p.add_argument("--out", type=str, default="hybrid/output/meridian_0_36")
    return p.parse_args()


def mirrored(r_grid: np.ndarray):
    x = np.concatenate([-r_grid[:0:-1], r_grid])
    ridx = np.abs(r_grid[None, :] - np.abs(x)[:, None]).argmin(axis=1)
    sign = np.where(x < 0.0, -1.0, 1.0)
    return x, ridx, sign


def main() -> None:
    args = parse_args()
    frames = []  # (t, n, br, bz, K, UB, Uth)
    r_grid = z_grid = None
    for path, t0 in zip(args.inputs, args.time0, strict=True):
        d = np.load(path, allow_pickle=False)
        r_grid, z_grid = d["r_grid"], d["z_grid"]
        steps = d["snap_t_idx"]
        have_led = "led_K" in d.files
        for k in range(0, steps.size, args.every):
            s = int(steps[k])
            t = t0 + s * args.dt
            if frames and t <= frames[-1][0] + 1e-9:
                continue
            e = (float(d["led_K"][s]), float(d["led_UB"][s]), float(d["led_Uth"][s])) if have_led else (np.nan,) * 3
            frames.append((t, d["snap_n"][k], d["snap_br"][k], d["snap_bz"][k], *e))
    print(f"{len(frames)} frames, t = {frames[0][0]:.2f} .. {frames[-1][0]:.2f}")

    x, ridx, sign = mirrored(r_grid)
    xx, zz = np.meshgrid(x, z_grid)
    pos = np.concatenate([f[1][f[1] > 0.0].ravel() for f in frames[:: max(len(frames) // 12, 1)]])
    norm = LogNorm(vmin=1.0, vmax=float(np.percentile(pos, 99.95)))

    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    cbar = None

    def draw(i: int) -> None:
        nonlocal cbar
        t, n, br, bz, k_e, ub, uth = frames[i]
        ax.clear()
        ax.set_facecolor("black")
        n_plane = np.ma.masked_where(n[ridx, :].T <= 1.0 + 1e-9, n[ridx, :].T)
        pcm = ax.pcolormesh(xx, zz, n_plane, shading="auto", cmap="magma", norm=norm)
        bx = sign[None, :] * br[ridx, :].T
        bzp = bz[ridx, :].T
        ax.streamplot(x, z_grid, bx, bzp, color="white", density=1.5, linewidth=0.5, arrowsize=0.6)
        ax.set_xlim(-args.x_max, args.x_max)
        ax.set_ylim(-args.z_max, args.z_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x  (R)")
        ax.set_ylabel("z")
        ax.set_title(f"Ion density + magnetic field lines   t = {t:5.2f}")
        if np.isfinite(k_e):
            ax.text(
                0.015, 0.03,
                f"K_ion={k_e:7.1f}   U_B={ub:6.1f}   U_th={uth:6.1f}   total={k_e + ub + uth:7.1f}",
                transform=ax.transAxes, color="white", fontsize=9, family="monospace",
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"),
            )
        if cbar is None:
            cbar = fig.colorbar(pcm, ax=ax, shrink=0.8, label="ion density (phi-averaged)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Static montage of six times.
    pick = np.linspace(0, len(frames) - 1, 6).astype(int)
    figm, axm = plt.subplots(2, 3, figsize=(17, 7.5), constrained_layout=True)
    for a, i in zip(axm.ravel(), pick, strict=True):
        t, n, br, bz, k_e, ub, uth = frames[i]
        a.set_facecolor("black")
        n_plane = np.ma.masked_where(n[ridx, :].T <= 1.0 + 1e-9, n[ridx, :].T)
        pcm = a.pcolormesh(xx, zz, n_plane, shading="auto", cmap="magma", norm=norm)
        a.streamplot(x, z_grid, sign[None, :] * br[ridx, :].T, bz[ridx, :].T, color="white", density=1.3, linewidth=0.5, arrowsize=0.6)
        a.set_xlim(-args.x_max, args.x_max)
        a.set_ylim(-args.z_max, args.z_max)
        a.set_aspect("equal")
        a.set_title(f"t = {t:.1f}")
    figm.colorbar(pcm, ax=axm.ravel().tolist(), shrink=0.8, label="ion density (phi-averaged)")
    figm.savefig(out.with_name(out.name + "_montage.png"), dpi=130)
    plt.close(figm)
    print("saved:", out.with_name(out.name + "_montage.png"))

    if shutil.which("ffmpeg"):
        path = out.with_suffix(".mp4")
        writer = FFMpegWriter(fps=args.fps, bitrate=3000)
    else:
        path = out.with_suffix(".gif")
        writer = PillowWriter(fps=args.fps)
    with writer.saving(fig, str(path), dpi=110):
        for i in range(len(frames)):
            draw(i)
            writer.grab_frame()
    print("saved:", path)


if __name__ == "__main__":
    main()
