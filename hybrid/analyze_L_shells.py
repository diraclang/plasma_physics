"""Dipole L-shell view of ion transport from chained run histories.

L = r^3 / (x^2 + y^2) is the equatorial crossing distance of the dipole field line through a
particle, so motion along a field line (bounce) does not change L and only cross-L transport
does.  Reports dN/dL(t), the flux-tube-normalized density n(L) ~ dN/dL / L^2 (the volume
between shells L and L+dL scales as L^2 dL for a dipole), and the L-space diffusion coefficient
D_LL = 1/2 d<(L - L0)^2>/dt.  Only the dipole is used for L (the perturbation field is ignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--lmin", type=float, default=1.5)
    p.add_argument("--lmax", type=float, default=9.5)
    p.add_argument("--dl", type=float, default=0.05)
    p.add_argument("--out", type=str, default="hybrid/output/L_shell")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    edges = np.arange(args.lmin, args.lmax + 1e-9, args.dl)
    centers = 0.5 * (edges[1:] + edges[:-1])
    times, dndl = [], []
    stats = {k: [] for k in ("mean", "std", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "msd", "frac_lt4")}
    L0 = None
    for path in args.inputs:
        d = np.load(path, allow_pickle=False)
        t = d["t"]
        x = d["x"]
        for i in range(0, t.size, args.every):
            if times and t[i] <= times[-1] + 1e-9:
                continue
            xi = x[:, i, :]
            rho2 = np.maximum(xi[:, 0] ** 2 + xi[:, 1] ** 2, 1e-12)
            L = (rho2 + xi[:, 2] ** 2) ** 1.5 / rho2
            if L0 is None:
                L0 = L.copy()
            h, _ = np.histogram(L, bins=edges)
            times.append(float(t[i]))
            dndl.append(h / args.dl)
            stats["mean"].append(L.mean())
            stats["std"].append(L.std())
            for k, q in (("p1", 1), ("p5", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("p99", 99)):
                stats[k].append(np.percentile(L, q))
            stats["msd"].append(np.mean((L - L0) ** 2))
            stats["frac_lt4"].append(np.mean(L < 4.0))
        del x
        print(f"{path}: t up to {times[-1]:.1f}", flush=True)
    times = np.asarray(times)
    dndl = np.asarray(dndl)
    stats = {k: np.asarray(v) for k, v in stats.items()}
    nL = dndl / centers[None, :] ** 2  # flux-tube-normalized density (arbitrary units)

    out = Path(args.out)
    np.savez(out.with_suffix(".npz"), t=times, Lc=centers, dNdL=dndl, nL=nL, **stats)

    # D_LL from the mean-square displacement in windows.
    print("D_LL = 1/2 d<(L-L0)^2>/dt   and   d var(L)/dt/2:")
    for lo, hi in ((0, 12), (12, 36), (36, 60), (60, 84)):
        m = (times >= lo) & (times <= hi)
        if m.sum() < 3:
            continue
        c_msd = np.polyfit(times[m], stats["msd"][m], 1)[0] / 2
        c_var = np.polyfit(times[m], stats["std"][m] ** 2, 1)[0] / 2
        print(f"  t {lo:3d}-{hi:3d}: D_LL(msd)={c_msd:.3e}   D_LL(var)={c_var:.3e}")

    fig = plt.figure(figsize=(17, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0:2])
    im = ax.pcolormesh(centers, times, np.where(dndl > 0, dndl, np.nan), shading="auto", cmap="magma",
                       norm=LogNorm(vmin=max(dndl[dndl > 0].min(), 20.0), vmax=dndl.max()))
    for k, c in (("p1", "w"), ("p50", "c"), ("p99", "w")):
        ax.plot(stats[k], times, color=c, lw=0.8, ls="--" if k != "p50" else "-")
    ax.set_xlabel("L = r^3/rho^2  (dipole L-shell)")
    ax.set_ylabel("time")
    ax.set_title("dN/dL vs time  (dashed: 1% / 99% percentiles, cyan: median)")
    fig.colorbar(im, ax=ax, label="ions per unit L")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(times, stats["mean"], label="mean L")
    for k in ("p1", "p5", "p50", "p95", "p99"):
        ax.plot(times, stats[k], lw=0.9, label=k)
    ax.set_xlabel("time")
    ax.set_ylabel("L")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("L-distribution percentiles")

    sel = [int(np.argmin(abs(times - tt))) for tt in (0, 12, 24, 36, 60, 84)]
    cols = plt.cm.viridis(np.linspace(0, 1, len(sel)))
    ax = fig.add_subplot(gs[1, 0])
    for i, c in zip(sel, cols, strict=True):
        ax.plot(centers, dndl[i], color=c, label=f"t={times[i]:.0f}")
    ax.set_yscale("log")
    ax.set_ylim(5, dndl.max() * 1.5)
    ax.set_xlim(2, 8)
    ax.set_xlabel("L")
    ax.set_ylabel("dN/dL")
    ax.legend()
    ax.set_title("ions per L-shell")

    ax = fig.add_subplot(gs[1, 1])
    for i, c in zip(sel, cols, strict=True):
        ax.plot(centers, nL[i], color=c, label=f"t={times[i]:.0f}")
    ax.set_yscale("log")
    ax.set_ylim(nL[nL > 0].min() * 5, nL.max() * 1.5)
    ax.set_xlim(2, 8)
    ax.set_xlabel("L")
    ax.set_ylabel("n(L) ~ (dN/dL) / L^2")
    ax.legend()
    ax.set_title("flux-tube-normalized density along each L")

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(times, stats["msd"], label="<(L-L0)^2>")
    ax.plot(times, stats["std"] ** 2, label="var(L)")
    ax.set_xlabel("time")
    ax.set_ylabel("L^2")
    ax.legend()
    ax.set_title("L-space spreading (slope/2 = D_LL)")
    fig.suptitle("Cross-L transport of the 200k ions (adiabatic, energy-conserving run, t = 0..84)")
    fig.savefig(out.with_suffix(".png"), dpi=120)
    print("saved:", out.with_suffix(".png"), out.with_suffix(".npz"))

    print("L percentiles / fraction L<4 at selected times:")
    for i in sel:
        print(f"  t={times[i]:5.1f} mean={stats['mean'][i]:.3f} std={stats['std'][i]:.3f} p1={stats['p1'][i]:.3f} p5={stats['p5'][i]:.3f} p50={stats['p50'][i]:.3f} p95={stats['p95'][i]:.3f} p99={stats['p99'][i]:.3f} f(L<4)={stats['frac_lt4'][i]:.4f}")


if __name__ == "__main__":
    main()
