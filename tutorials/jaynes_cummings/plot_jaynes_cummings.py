#!/usr/bin/env python3
"""Plot cavity and atom populations for the Jaynes–Cummings model."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows])
            for key in rows[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--liquid", default="liquid_jaynes_cummings.csv")
    parser.add_argument("--qutip", default="qutip_jaynes_cummings.csv")
    parser.add_argument("--output", default="jaynes_cummings_comparison.png")
    args = parser.parse_args()
    liq = read(args.liquid)
    qutip = read(args.qutip) if Path(args.qutip).exists() else None

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    panels = [("photon_n", "Cavity photon number $\\langle a^\\dagger a \\rangle$"),
              ("atom_p", "Atomic excitation $\\langle \\sigma_+\\sigma_- \\rangle$")]
    for ax, (key, ylabel) in zip(axes, panels):
        ax.plot(liq["time"], liq[key], color="tab:blue", lw=2,
                label="LiQuID MCWF")
        sem = liq[key.replace("photon_n", "photon_sem").replace("atom_p", "atom_sem")]
        ax.fill_between(liq["time"], liq[key] - sem, liq[key] + sem,
                        color="tab:blue", alpha=0.15)
        if qutip is not None:
            qkey = "photon_n" if key == "photon_n" else "atom_p"
            ax.plot(qutip["time"], qutip[qkey], "r--", lw=1.6,
                    label="QuTiP mesolve")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (1/$\\omega_c$ units)")
    fig.suptitle("Jaynes–Cummings vacuum Rabi oscillations", y=0.99)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
      
