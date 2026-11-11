#!/usr/bin/env python3
"""Generate QuTiP reference traces for the qubit-dynamics tutorial."""
import argparse
import csv
import numpy as np


def save_trace(path, case, t, result):
    with open(path, "a", newline="") as handle:
        writer = csv.writer(handle)
        for i, time in enumerate(t):
            writer.writerow([case, f"{time:.12g}", *[
                f"{float(result.expect[k][i]):.12g}" for k in range(3)
            ]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="qutip_qubit_dynamics.csv")
    args = parser.parse_args()

    try:
        from qutip import basis, mesolve, sigmam, sigmax, sigmay, sigmaz
    except ImportError as exc:
        raise SystemExit("Install QuTiP with: python3 -m pip install qutip") from exc

    delta = 2.0 * np.pi
    g = 0.25
    theta = 0.2 * np.pi
    psi0 = basis(2, 0)
    t_basic = np.linspace(0.0, 5.0, 100)
    t_bloch = np.linspace(0.0, 5.0, 1000)
    sx, sy, sz = sigmax(), sigmay(), sigmaz()

    basic = mesolve(delta / 2.0 * sx, psi0, t_basic,
                    [np.sqrt(g) * sz], e_ops=[sz])
    rotating_H = delta * (np.cos(theta) * sz + np.sin(theta) * sx)
    rotating = mesolve(rotating_H, psi0, t_bloch, [], e_ops=[sx, sy, sz])
    dephase = mesolve(rotating_H, psi0, t_bloch,
                      [np.sqrt(0.5) * sz], e_ops=[sx, sy, sz])
    relax = mesolve(rotating_H, psi0, t_bloch,
                    [np.sqrt(0.5) * sigmam()], e_ops=[sx, sy, sz])

    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "time", "x", "y", "z"])
        for i, time in enumerate(t_basic):
            writer.writerow(["basic", f"{time:.12g}", "", "",
                             f"{float(basic.expect[0][i]):.12g}"])
        for name, result in [("rotating", rotating), ("dephase", dephase),
                             ("relax", relax)]:
            for i, time in enumerate(t_bloch):
                writer.writerow([name, f"{time:.12g}",
                                 *[f"{float(result.expect[k][i]):.12g}"
                                   for k in range(3)]])
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
      
