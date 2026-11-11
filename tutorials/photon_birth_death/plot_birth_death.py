#!/usr/bin/env python3
"""Plot LiQuID and QuTiP photon birth/death trajectories side by side.

Expected inputs are the CSV files produced by 10_photon_birth_death and
 generate_qutip_reference.py. QuTiP curves are optional; the plot still
renders LiQuID and the mesolve reference when only those files are present.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NTRAJ = [1, 5, 15, 904]


def load_csv(path: Path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    time = np.array([float(row["time"]) for row in rows])
    data = {key: np.array([
        float(row[key]) if row[key] else np.nan for row in rows
    ]) for key in rows[0] if key != "time"}
    return time, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--liquid", default="liquid_birth_death.csv")
    parser.add_argument("--qutip", default="qutip_birth_death.csv")
    parser.add_argument("--mesolve", default="qutip_birth_death_mesolve.csv")
    parser.add_argument("--output", default="photon_birth_death_comparison.png")
    args = parser.parse_args()

    t, liquid = load_csv(Path(args.liquid))
    qutip = {}
    if Path(args.qutip).exists():
        _, qutip = load_csv(Path(args.qutip))
    master = {}
    if Path(args.mesolve).exists():
        _, master = load_csv(Path(args.mesolve))

    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    fig.subplots_adjust(hspace=0.0)
    for ax, n in zip(axes, NTRAJ):
        mean = liquid[f"mean_n{n}"]
        sem = liquid[f"sem_n{n}"]
        ax.plot(t, mean, "b", lw=2, label=f"LiQuID, N={n}")
        if n > 1:
            ax.fill_between(t, mean - sem, mean + sem, color="b", alpha=0.12)
        if f"mean_n{n}" in qutip:
            ax.plot(t, qutip[f"mean_n{n}"], "g-.", lw=1.5,
                    label=f"QuTiP MC, N={n}")
        if "mean_mesolve" in master:
            ax.plot(t, master["mean_mesolve"], "r--", lw=1.5,
                    label="QuTiP mesolve" if n == 1 else None)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel(r"$\langle n \rangle$")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Photon birth and death in a cavity: LiQuID vs QuTiP", y=0.995)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
      
