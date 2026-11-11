#!/usr/bin/env python3
"""Generate the QuTiP reference CSV for the LiQuID comparison.

This reproduces the model in the QuTiP photon birth/death tutorial:
N=5, H=a^dagger a, initial state |1>, thermal bath with kappa=1/0.129
and nth=0.063, and tlist=np.linspace(0, 0.8, 100).
"""
import argparse
import csv
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="qutip_birth_death.csv")
    args = parser.parse_args()

    try:
        from qutip import (basis, destroy, mesolve, mcsolve)
    except ImportError as exc:
        raise SystemExit(
            "QuTiP is required for the reference run. Install it with "
            "'python3 -m pip install qutip', then rerun this script."
        ) from exc

    N = 5
    kappa = 1.0 / 0.129
    nth = 0.063
    tlist = np.linspace(0.0, 0.8, 100)
    ntraj_values = [1, 5, 15, 904]

    a = destroy(N)
    H = a.dag() * a
    psi0 = basis(N, 1)
    c_ops = [
        np.sqrt(kappa * (1.0 + nth)) * a,
        np.sqrt(kappa * nth) * a.dag(),
    ]
    e_ops = [a.dag() * a]

    master = mesolve(H, psi0, tlist, c_ops, e_ops=e_ops)
    trajectories = [
        mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=n).expect[0]
        for n in ntraj_values
    ]

    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["time"]
        for n in ntraj_values:
            header += [f"mean_n{n}", f"sem_n{n}"]
        writer.writerow(header)
        for i, t in enumerate(tlist):
            row = [f"{t:.12g}"]
            for values in trajectories:
                row += [f"{values[i]:.12g}", ""]
            writer.writerow(row)

    np.savetxt(
        args.output.replace(".csv", "_mesolve.csv"),
        np.column_stack((tlist, master.expect[0])),
        delimiter=",",
        header="time,mean_mesolve",
        comments="",
    )
    print(f"wrote {args.output} and {args.output.replace('.csv', '_mesolve.csv')}")


if __name__ == "__main__":
    main()
      
