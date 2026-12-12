"""Summarize the per-step energy ledger (led_* arrays) of a hybrid run.

Rates are time averages over the run, in code units (power = energy / time).
"""
from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("--skip", type=int, default=0, help="Skip the first N steps")
    args = p.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    dt = float(d["led_dt"])
    s = slice(args.skip, None)
    K, UB, Uth = d["led_K"][s], d["led_UB"][s], d["led_Uth"][s]
    n = K.size - 1
    T = n * dt
    dK = (K[-1] - K[0]) / T
    dUB = (UB[-1] - UB[0]) / T
    dUth = (Uth[-1] - Uth[0]) / T

    def mean(name: str) -> float:
        return float(np.mean(d[f"led_{name}"][s][:-1]))

    JE, Pion, Pelec = mean("JE"), mean("P_ion"), mean("P_elec")
    flux = mean("poynting_out")
    print(f"file: {args.npz}   steps={n}  T={T:.3f}  n_ref={float(d['led_n_ref']):.4g}")
    print()
    print("Energy levels at start -> end")
    print(f"  K_ion  {K[0]:.6e} -> {K[-1]:.6e}")
    print(f"  U_B    {UB[0]:.6e} -> {UB[-1]:.6e}   (perturbation field)")
    print(f"  U_th   {Uth[0]:.6e} -> {Uth[-1]:.6e}   (electron thermal)")
    print()
    print("Measured rates")
    print(f"  dK/dt    = {dK:+.4e}")
    print(f"  dU_B/dt  = {dUB:+.4e}")
    print(f"  dU_th/dt = {dUth:+.4e}")
    print(f"  total d(K+U_B+U_th)/dt = {dK + dUB + dUth:+.4e}   <- non-conservation")
    print()
    print("Ledger terms (power into / out of each channel)")
    print(f"  ion work  int n u_i.E      = {Pion:+.4e}   (vs measured dK/dt {dK:+.4e})")
    print(f"    motional (-u_i x B)      = {mean('P_ion_mot'):+.4e}   (should be ~0)")
    print(f"    Hall                     = {mean('P_ion_hall'):+.4e}")
    print(f"    electron pressure        = {mean('P_ion_pe'):+.4e}")
    print(f"    resistive                = {mean('P_ion_res'):+.4e}")
    print(f"    E clip correction        = {mean('P_ion_clip'):+.4e}")
    print(f"  electron-side int (J - n u_i).E = {Pelec:+.4e}   (power into electron fluid)")
    print(f"  u_e . grad p_e work        = {mean('P_pe_work'):+.4e}")
    print(f"  UNACCOUNTED electron-side  = {Pelec - mean('P_pe_work') - mean('joule'):+.4e}   (J_e.E - u_e.grad p_e - Joule; ~0 if consistent)")
    print(f"  Joule  eta J^2             = {mean('joule'):+.4e}")
    if "led_JE_mot" in d.files:
        print()
        print("int J.E split by Ohm-law term (J = curl dB / mu0, unclipped)")
        for nm, label in (("mot", "motional -u_i x B"), ("hall", "Hall"), ("pe", "electron pressure"),
                          ("res", "resistive"), ("clip", "E clip correction")):
            print(f"  {label:20s} = {mean('JE_' + nm):+.4e}")
        print()
        print("Motional J.E  vs  ion Hall work, by local ion density (lo < floor <= mid < hall floor <= hi)")
        for nm in ("lo", "mid", "hi"):
            print(f"  {nm:3s}  J.E_motional = {mean('JE_mot_' + nm):+.4e}   ion Hall work = {mean('P_ion_hall_' + nm):+.4e}")
        print()
        print("Counterfactual ion Hall work (the consistent value equals J.E_motional)")
        print(f"  as run (clipped J, limited n_h)   = {mean('hallA'):+.4e}")
        print(f"  without J clip                    = {mean('hallB_noJclip'):+.4e}")
        print(f"  without Hall floor/whistler limit = {mean('hallB_nolimit'):+.4e}")
        print(f"  without either                    = {mean('hallB_neither'):+.4e}")
    print()
    print("Poynting check:  dU_B/dt  =  -int J.E  -  outward flux  + residual")
    print(f"  -int J.E        = {-JE:+.4e}")
    print(f"  -outward flux   = {-flux:+.4e}")
    print(f"  residual        = {dUB + JE + flux:+.4e}   (discretization / clip errors)")
    print()
    print("Numerical-limiter activity (mean fraction of cells)")
    for k in ("eclip_frac", "jclip_frac", "floor_frac", "hall_lim_frac"):
        print(f"  {k:14s} = {mean(k):.4f}")

    if "led_euler" in d.files:
        euler = mean("euler") / dt
        ion_err = dK - Pion
        bath = dUth - Pelec
        print()
        print("Closed energy budget (mimetic Faraday).  Rates, d(K+U_B+U_th)/dt =")
        print(f"  ion transfer error  (dK/dt - int n u_i.E)    = {ion_err:+.4e}   (particle/grid interpolation)")
        print(f"  Euler time-step term (+1/2 |dB|^2 / dt)      = {euler:+.4e}   (O(dt^2) integration error)")
        print(f"  closure/bath term   (dU_th/dt - P_elec)      = {bath:+.4e}   (isothermal bath or thermal-eq. error)")
        print(f"  Faraday vs -int J.E mismatch                 = {dUB + JE - euler:+.4e}   (should be ~0 by construction)")
        tot = ion_err + euler + bath + (dUB + JE - euler)
        print(f"  sum                                          = {tot:+.4e}   vs measured {dK + dUB + dUth:+.4e}")
        print(f"  boundary projection removed from the restart state: U_B = {float(d['led_U_bc_removed']):.4e}")


if __name__ == "__main__":
    main()
