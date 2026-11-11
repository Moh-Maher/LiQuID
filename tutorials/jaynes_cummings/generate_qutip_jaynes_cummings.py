#!/usr/bin/env python3
"""Generate QuTiP reference data for the Jaynes–Cummings lecture."""
import argparse
import csv
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="qutip_jaynes_cummings.csv")
    args = parser.parse_args()
    try:
        from qutip import basis, destroy, mesolve, qeye, sigmam, tensor
    except ImportError as exc:
        raise SystemExit("Install QuTiP with: python3 -m pip install qutip") from exc

    N = 15
    wc = wa = 1.0 * 2.0 * np.pi
    g = 0.05 * 2.0 * np.pi
    kappa = 0.005
    gamma = 0.05
    tlist = np.linspace(0.0, 25.0, 101)
    psi0 = tensor(basis(N, 0), basis(2, 1))
    a = tensor(destroy(N), qeye(2))
    sm = tensor(qeye(N), destroy(2))
    H = wc * a.dag() * a + wa * sm.dag() * sm + g * (a.dag() * sm + a * sm.dag())
    c_ops = [np.sqrt(kappa) * a, np.sqrt(gamma) * sm]
    result = mesolve(H, psi0, tlist, c_ops,
                     e_ops=[a.dag() * a, sm.dag() * sm])

    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "photon_n", "atom_p"])
        for i, time in enumerate(tlist):
            writer.writerow([f"{time:.12g}", f"{float(result.expect[0][i]):.12g}",
                             f"{float(result.expect[1][i]):.12g}"])
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
      
