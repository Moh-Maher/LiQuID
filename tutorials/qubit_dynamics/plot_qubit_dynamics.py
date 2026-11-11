#!/usr/bin/env python3
"""Plot LiQuID and QuTiP versions of the single-qubit dynamics tutorial."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path):
    data = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            case = row["case"]
            data.setdefault(case, {k: [] for k in ["time", "x", "y", "z", "x_sem", "y_sem", "z_sem"]})
            for key in data[case]:
                if row.get(key, "") != "":
                    data[case][key].append(float(row[key]))
    return {case: {key: np.asarray(values) for key, values in cols.items()}
            for case, cols in data.items()}


def load_analytic(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (np.array([float(r["time"]) for r in rows]),
            np.array([float(r["sz_analytic"]) for r in rows]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--liquid", default="liquid_qubit_dynamics.csv")
    parser.add_argument("--analytic", default="liquid_qubit_dynamics.csv.analytic.csv")
    parser.add_argument("--qutip", default="qutip_qubit_dynamics.csv")
    parser.add_argument("--output", default="qubit_dynamics_comparison.png")
    args = parser.parse_args()

    liq = load(args.liquid)
    qutip = load(args.qutip) if Path(args.qutip).exists() else {}
    ta, za = load_analytic(args.analytic)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(2, 2, 1)
    basic = liq["basic"]
    ax.plot(basic["time"], basic["z"], lw=1.8, label="LiQuID MCWF")
    ax.fill_between(basic["time"], basic["z"] - basic["z_sem"],
                    basic["z"] + basic["z_sem"], alpha=0.15)
    ax.plot(ta, za, "k--", lw=1.5, label="analytic")
    if "basic" in qutip:
        ax.scatter(qutip["basic"]["time"], qutip["basic"]["z"],
                   s=10, c="r", marker="x", label="QuTiP mesolve")
    ax.set_title("Damped $\\langle \\sigma_z \\rangle$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("$\\langle \\sigma_z \\rangle$")
    ax.legend(fontsize=8); ax.grid(alpha=0.2)

    cases = [("rotating", "Unitary rotation"), ("dephase", "Dephasing"),
             ("relax", "Relaxation")]
    for index, (case, title) in enumerate(cases, start=2):
        ax = fig.add_subplot(2, 2, index, projection="3d")
        l = liq[case]
        ax.plot(l["x"], l["y"], l["z"], lw=1.8, label="LiQuID")
        if case in qutip:
            q = qutip[case]
            ax.plot(q["x"], q["y"], q["z"], "r--", lw=1.2, label="QuTiP")
        ax.scatter([0], [0], [1], c="black", s=25, label="initial")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_xlabel("$\\langle \\sigma_x \\rangle$")
        ax.set_ylabel("$\\langle \\sigma_y \\rangle$")
        ax.set_zlabel("$\\langle \\sigma_z \\rangle$")
        ax.set_title(title); ax.legend(fontsize=8)
    fig.suptitle("Single-qubit dynamics: LiQuID versus QuTiP", y=0.98)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
      
