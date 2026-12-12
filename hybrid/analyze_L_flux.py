"""L-shell labels that include the perturbation field.

Step 1 (all ions, all stored times): axisymmetric flux label.  psi(r,z) = psi_dipole + dpsi with
dpsi = int_0^r <dBz> r' dr' from the phi-averaged perturbation; each ion gets
L_eff = equatorial radius with the same psi (reduces to r^3/rho^2 for a pure dipole).
Step 2 (random sample, a few times): 3D RK4 field-line tracing through the saved 3D dB snapshots
to the equator; compares L_3D with L_eff and with the dipole L.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M_DIP = 100.0


def interp_rz(a: np.ndarray, rho, z, r_grid, z_grid):
    dr, dz = r_grid[1] - r_grid[0], z_grid[1] - z_grid[0]
    fr = np.clip((rho - r_grid[0]) / dr, 0, r_grid.size - 1 - 1e-9)
    fz = np.clip((z - z_grid[0]) / dz, 0, z_grid.size - 1 - 1e-9)
    i, k = np.floor(fr).astype(int), np.floor(fz).astype(int)
    wr, wz = fr - i, fz - k
    return ((1 - wr) * (1 - wz) * a[i, k] + wr * (1 - wz) * a[i + 1, k]
            + (1 - wr) * wz * a[i, k + 1] + wr * wz * a[i + 1, k + 1])


def interp3(arrs, rho, phi, z, r_grid, z_grid, nphi):
    dr, dz, dphi = r_grid[1] - r_grid[0], z_grid[1] - z_grid[0], 2 * np.pi / nphi
    fr = np.clip((rho - r_grid[0]) / dr, 0, r_grid.size - 1 - 1e-9)
    fz = np.clip((z - z_grid[0]) / dz, 0, z_grid.size - 1 - 1e-9)
    fp = np.mod(phi, 2 * np.pi) / dphi
    i, k, p = np.floor(fr).astype(int), np.floor(fz).astype(int), np.floor(fp).astype(int)
    wr, wz, wp = fr - i, fz - k, fp - p
    p0, p1 = p % nphi, (p + 1) % nphi
    out = []
    for a in arrs:
        v = 0.0
        for ii, wri in ((i, 1 - wr), (i + 1, wr)):
            for kk, wzk in ((k, 1 - wz), (k + 1, wz)):
                v = v + wri * wzk * ((1 - wp) * a[ii, p0, kk] + wp * a[ii, p1, kk])
        out.append(v)
    return out


def b_total(x, d3, r_grid, z_grid, nphi):
    px, py, pz = x[:, 0], x[:, 1], x[:, 2]
    rho = np.hypot(px, py)
    phi = np.arctan2(py, px)
    dbr, dbphi, dbz = interp3(d3, rho, phi, pz, r_grid, z_grid, nphi)
    c, s = np.where(rho > 0, px / np.maximum(rho, 1e-12), 1.0), np.where(rho > 0, py / np.maximum(rho, 1e-12), 0.0)
    r2 = px * px + py * py + pz * pz
    r5 = r2 ** 2.5
    r3 = r2 ** 1.5
    bx = dbr * c - dbphi * s + 3 * px * M_DIP * pz / r5
    by = dbr * s + dbphi * c + 3 * py * M_DIP * pz / r5
    bz = dbz + 3 * pz * M_DIP * pz / r5 - M_DIP / r3
    return np.stack([bx, by, bz], axis=1)


def trace_to_equator(x0, d3, r_grid, z_grid, nphi, ds=0.02, nmax=500):
    x = x0.copy()
    n = x.shape[0]
    b0 = b_total(x, d3, r_grid, z_grid, nphi)
    sigma = -np.sign(x[:, 2] * b0[:, 2])
    sigma[sigma == 0] = 1.0
    Leq = np.full(n, np.nan)
    active = np.abs(x[:, 2]) > 1e-3
    Leq[~active] = np.hypot(x[~active, 0], x[~active, 1])

    def f(y, idx):
        b = b_total(y, d3, r_grid, z_grid, nphi)
        return sigma[idx, None] * b / np.linalg.norm(b, axis=1)[:, None]

    for _ in range(nmax):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        y = x[idx]
        k1 = f(y, idx)
        k2 = f(y + 0.5 * ds * k1, idx)
        k3 = f(y + 0.5 * ds * k2, idx)
        k4 = f(y + ds * k3, idx)
        yn = y + ds / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        cross = np.sign(yn[:, 2]) != np.sign(y[:, 2])
        t = y[:, 2] / (y[:, 2] - yn[:, 2])
        xc = y + t[:, None] * (yn - y)
        Leq[idx[cross]] = np.hypot(xc[cross, 0], xc[cross, 1])
        x[idx] = yn
        active[idx[cross]] = False
    return Leq


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--sample", type=int, default=5000)
    p.add_argument("--sample-times", nargs="+", type=float, default=[0, 12, 24, 36, 48, 60, 72, 84])
    p.add_argument("--out", type=str, default="hybrid/output/L_flux")
    args = p.parse_args()

    rng = np.random.default_rng(0)
    samp = None
    times = []
    st = {k: [] for k in ("mean_d", "std_d", "mean_e", "std_e", "p1_d", "p99_d", "p1_e", "p99_e", "msd_d", "msd_e", "div")}
    L0d = L0e = None
    trace_rows = []
    r_fine = np.arange(1.0, 9.95, 0.01)

    for path, t0 in zip(args.inputs, [0.0] + [None] * (len(args.inputs) - 1), strict=True):
        d = np.load(path, allow_pickle=False)
        r_grid, z_grid = d["r_grid"], d["z_grid"]
        dr, dz = r_grid[1] - r_grid[0], z_grid[1] - z_grid[0]
        nphi = int(d["nphi"])
        t = d["t"]
        hs = d["hist_step"]
        x = d["x"]
        s_idx = d["snap_t_idx"]
        s_dbz, s_dbr = d["snap_dbz"], d["snap_dbr"]
        have3d = "snap3d_t_idx" in d.files
        s3 = d["snap3d_t_idx"] if have3d else np.array([], dtype=int)
        nr = r_grid.size
        if samp is None:
            samp = rng.choice(x.shape[0], args.sample, replace=False)
        for i in range(0, t.size, args.every):
            tt = float(t[i])
            if times and tt <= times[-1] + 1e-9:
                continue
            step = int(hs[i])
            k = int(np.argmin(abs(s_idx - step)))
            xi = x[:, i, :]
            rho = np.hypot(xi[:, 0], xi[:, 1])
            z = xi[:, 2]
            rho2 = np.maximum(rho ** 2, 1e-12)
            Ld = (rho2 + z ** 2) ** 1.5 / rho2

            dbz = s_dbz[k]
            f = r_grid[:, None] * dbz
            dpsi = np.concatenate([np.zeros((1, dbz.shape[1])), np.cumsum(0.5 * (f[1:] + f[:-1]) * dr, axis=0)], axis=0)
            psi_p = M_DIP * rho ** 2 / (rho ** 2 + z ** 2) ** 1.5 + interp_rz(dpsi, rho, z, r_grid, z_grid)
            izm = np.argmin(abs(z_grid))
            dpsi_eq = 0.5 * (dpsi[:, izm] + dpsi[:, izm - 1]) if z_grid[izm] > 0 else 0.5 * (dpsi[:, izm] + dpsi[:, izm + 1])
            psi_eq = M_DIP / r_fine + np.interp(r_fine, r_grid, dpsi_eq)
            Le = np.interp(psi_p, psi_eq[::-1], r_fine[::-1])
            # solenoidality check: d(dpsi)/dz = -r dBr
            dz_dpsi = np.gradient(dpsi, dz, axis=1)
            rb = -r_grid[:, None] * s_dbr[k]
            sl = (r_grid > 2) & (r_grid < 8)
            zz = abs(z_grid) < 2
            mism = np.sqrt(np.mean((dz_dpsi - rb)[np.ix_(sl, zz)] ** 2)) / max(np.sqrt(np.mean(rb[np.ix_(sl, zz)] ** 2)), 1e-12)

            if L0d is None:
                L0d, L0e = Ld.copy(), Le.copy()
            times.append(tt)
            for key, arr in (("d", Ld), ("e", Le)):
                st[f"mean_{key}"].append(arr.mean())
                st[f"std_{key}"].append(arr.std())
                st[f"p1_{key}"].append(np.percentile(arr, 1))
                st[f"p99_{key}"].append(np.percentile(arr, 99))
            st["msd_d"].append(np.mean((Ld - L0d) ** 2))
            st["msd_e"].append(np.mean((Le - L0e) ** 2))
            st["div"].append(mism)

            if have3d and any(abs(tt - ts) < 1e-6 for ts in args.sample_times):
                j = np.nonzero(s3 == step)[0]
                if j.size:
                    j = int(j[0])
                    d3 = [d["snap3d_dbr"][j].astype(float), d["snap3d_dbphi"][j].astype(float), d["snap3d_dbz"][j].astype(float)]
                    L3 = trace_to_equator(xi[samp], d3, r_grid, z_grid, nphi)
                    trace_rows.append((tt, Ld[samp], Le[samp], L3))
                    ok = np.isfinite(L3)
                    print(f"t={tt:5.1f} trace ok {ok.mean():.4f}  rms(L3-Le)={np.sqrt(np.mean((L3[ok]-Le[samp][ok])**2)):.4f}  rms(L3-Ld)={np.sqrt(np.mean((L3[ok]-Ld[samp][ok])**2)):.4f}  rms(Le-Ld)={np.sqrt(np.mean((Le[samp][ok]-Ld[samp][ok])**2)):.4f}  std L3={L3[ok].std():.3f} Le={Le[samp][ok].std():.3f} Ld={Ld[samp][ok].std():.3f}", flush=True)
        del x
        print(f"{path}: t up to {times[-1]:.1f}", flush=True)

    times = np.asarray(times)
    st = {k: np.asarray(v) for k, v in st.items()}
    out = Path(args.out)
    np.savez(out.with_suffix(".npz"), t=times, **st)
    print("\nD_LL = 1/2 d<(L-L0)^2>/dt   [dipole L | flux L_eff]")
    for lo, hi in ((0, 12), (12, 36), (36, 60), (60, 84)):
        m = (times >= lo) & (times <= hi)
        a = np.polyfit(times[m], st["msd_d"][m], 1)[0] / 2
        b = np.polyfit(times[m], st["msd_e"][m], 1)[0] / 2
        print(f"  t {lo:3d}-{hi:3d}: {a:+.3e} | {b:+.3e}")
    print("\ntime  std(Ld) std(Le)   p1(Ld) p1(Le)   p99(Ld) p99(Le)   solenoidal mismatch")
    for tt in (0, 12, 24, 36, 48, 60, 72, 84):
        i = int(np.argmin(abs(times - tt)))
        print(f"{times[i]:5.1f} {st['std_d'][i]:.3f} {st['std_e'][i]:.3f}   {st['p1_d'][i]:.3f} {st['p1_e'][i]:.3f}   {st['p99_d'][i]:.3f} {st['p99_e'][i]:.3f}   {st['div'][i]:.3f}")

    fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    a = ax[0, 0]
    for key, c, lab in (("d", "tab:blue", "dipole L"), ("e", "tab:red", "flux L_eff (dipole + dB)")):
        a.plot(times, st[f"mean_{key}"], c=c, label=f"mean, {lab}")
        a.fill_between(times, st[f"p1_{key}"], st[f"p99_{key}"], color=c, alpha=0.2, label=f"1-99%, {lab}")
    a.set_xlabel("time")
    a.set_ylabel("L")
    a.legend(fontsize=8)
    a.set_title("L distribution")
    a = ax[0, 1]
    a.plot(times, st["msd_d"], label="dipole L")
    a.plot(times, st["msd_e"], label="flux L_eff")
    a.set_xlabel("time")
    a.set_ylabel("<(L-L0)^2>")
    a.legend()
    a.set_title("L-space spreading")
    a = ax[1, 0]
    a.plot(times, st["std_d"], label="std dipole L")
    a.plot(times, st["std_e"], label="std L_eff")
    a.plot(times, st["div"], label="solenoidal mismatch of dpsi")
    a.set_xlabel("time")
    a.legend()
    a.set_title("spread and consistency check")
    a = ax[1, 1]
    if trace_rows:
        tt, ld, le, l3 = trace_rows[-1]
        ok = np.isfinite(l3)
        a.scatter(le[ok], l3[ok], s=2, label=f"L_3D vs L_eff (t={tt:.0f})")
        a.scatter(ld[ok], l3[ok], s=2, label="L_3D vs dipole L")
        lim = [min(l3[ok].min(), le[ok].min()) - 0.1, max(l3[ok].max(), le[ok].max()) + 0.1]
        a.plot(lim, lim, "k--", lw=0.8)
        a.set_xlabel("L_eff or dipole L")
        a.set_ylabel("L_3D (traced)")
        a.legend()
        a.set_title("3D-traced L vs axisymmetric labels (sample)")
    fig.savefig(out.with_suffix(".png"), dpi=120)
    print("saved:", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
