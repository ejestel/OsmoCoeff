#!/usr/bin/env python3
"""
Box-area (Lx*Ly) time series over NPT equilibration + production, FBP and HP, two box lengths, for the runs of THIS repository
(the counterpart of osmcoeff-salts-analysis/box_area_analysis/box_area_timeseries.py, results/box_4.8x4.8x14.4_vs_18.0).

    python Analysis/box_area/compare_box_area.py --runs <runs folder>

Area = Box Volume / Lz from each stage's *_state_data.csv (Lz is fixed by ZFixed and is read from the replicate records); time is
cumulative: NPT (first stage) then production. Default cases: FBP and HP at 14.4 nm and their clone at 18 nm, NaCl 3.5 mol/kg.

Writes to <runs>/analysis/comparisons/box_area_<short>/ :
  area_mean_overlay.png          replicate mean +/- std of every case on one axis (colour = box, solid = FBP, dashed = HP)
  area_timeseries.png            one panel per method, every replicate of both boxes
  area_per_replicate_<method>.png  one small panel per replicate, both boxes overlaid
  area_timeseries_<case>.csv, area_summary.csv   long tables and per-replicate statistics
"""
import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_style  # noqa: E402

plot_style.apply()

STEP_FS = 2.0                      # the dispatcher's time step (settings time_step_fs, checked against the records)
BLUE, ORANGE = "#0072B2", "#E69F00"
# case name: (run folder, k tag, method, colour, label)
CASES = {
    "FBP_144": ("FBP_NaCl_TIP3P_144", "k4184", "FBP", BLUE, "14.4 nm"),
    "HP_144": ("HP_NaCl_TIP3P_144", "k0p796", "HP", BLUE, "14.4 nm"),
    "FBP_180_clone": ("FBP_NaCl_TIP3P_180_clone", "k4184", "FBP", ORANGE, "18.0 nm"),
    "HP_180_clone": ("HP_NaCl_TIP3P_180_clone", "k0p796", "HP", ORANGE, "18.0 nm"),
}
ORDER = ["FBP_180_clone", "HP_180_clone", "FBP_144", "HP_144"]       # drawn in this order, the last on top


def lz_of(runs, folder):
    rec = sorted((Path(runs) / folder / "run_records").glob("35m_*_r*/record.json"))[0]
    s = json.loads(rec.read_text())["settings"]
    return s["lz_nm"], s.get("time_step_fs", STEP_FS)


def load_stage(path, lz, dt_fs):
    df = pd.read_csv(path)
    df.columns = [c.strip('#"') for c in df.columns]
    return df["Step"].to_numpy() * dt_fs * 1e-6, df["Box Volume (nm^3)"].to_numpy() / lz       # ns, nm^2


def load_case(runs, name):
    folder, ktag, *_ = CASES[name]
    lz, dt = lz_of(runs, folder)
    rows = []
    for d in sorted(glob.glob(str(Path(runs) / folder / f"prod_sim_35m_{ktag}_r*")), key=lambda s: int(s.rsplit("_r", 1)[1])):
        r = int(d.rsplit("_r", 1)[1])
        offset = 0.0
        for stage in ("equil_sim_NPT", "prod_sim"):
            f = glob.glob(str(Path(runs) / folder / f"{stage}_35m_{ktag}_r{r}" / "*_state_data.csv"))
            if not f:
                continue
            t, a = load_stage(f[0], lz, dt)
            rows.append(pd.DataFrame({"replicate": r, "stage": "NPT" if stage.startswith("equil") else "prod",
                                      "time_ns": t + offset, "area_nm2": a}))
            offset += t[-1]
    return pd.concat(rows, ignore_index=True), lz


def summarize(name, df):
    out = []
    for r, g in df.groupby("replicate"):
        npt, prod = g[g.stage == "NPT"].area_nm2, g[g.stage == "prod"].area_nm2
        n = max(1, len(prod) // 10)
        out.append(dict(case=name, replicate=r, npt_last_nm2=npt.iloc[-1], prod_first_nm2=prod.iloc[0], prod_mean_nm2=prod.mean(),
                        prod_std_nm2=prod.std(), prod_min_nm2=prod.min(), prod_max_nm2=prod.max(),
                        prod_drift_nm2=prod.iloc[-n:].mean() - prod.iloc[:n].mean()))
    return pd.DataFrame(out)


def style(ax):
    ax.grid(color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or Path(a.runs) / "analysis" / "comparisons" / "box_area_14.4nm_vs_18.0nm"
    out.mkdir(parents=True, exist_ok=True)

    data, lzs = {}, {}
    for name in ORDER:
        data[name], lzs[name] = load_case(a.runs, name)
        data[name].assign(box=CASES[name][4]).to_csv(out / f"area_timeseries_{name}.csv", index=False)
        print(f"  {name}: {data[name].replicate.nunique()} replicates, Lz {lzs[name]} nm")
    summ = pd.concat([summarize(n, d) for n, d in data.items()], ignore_index=True)
    summ["box"] = summ["case"].map(lambda c: CASES[c][4])
    summ.to_csv(out / "area_summary.csv", index=False)
    print(summ.groupby("case")[["npt_last_nm2", "prod_mean_nm2", "prod_std_nm2", "prod_drift_nm2"]].mean().round(3).to_string())

    t_npt = data[ORDER[0]].query("stage == 'NPT'").time_ns.max()
    ymin = min(d.area_nm2.min() for d in data.values()) - 0.1
    ymax = max(d.area_nm2.max() for d in data.values()) + 0.1

    # replicate mean +/- std of every case
    fig, ax = plt.subplots(figsize=(15, 7.2), constrained_layout=True)
    for name in ORDER:
        _, _, method, col, box = CASES[name]
        d = data[name].assign(tb=data[name].time_ns.round(3))
        g = d.groupby("tb").area_nm2
        m, s = g.mean(), g.std()
        prod = summ[summ["case"] == name].prod_mean_nm2.mean()
        ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.15, lw=0)
        ax.plot(m.index, m, color=col, ls="-" if method == "FBP" else "--", lw=1.5,
                label=f"{box}, {method} (n={d.replicate.nunique()}; prod mean {prod:.3f} nm²)")
    ax.axvline(t_npt, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("time (ns, NPT + production)")
    ax.set_ylabel("box area Lx·Ly (nm²)")
    ax.legend(title="replicate mean ± std", frameon=False, fontsize=13, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("NaCl (3.5 mol/kg), FBP and HP: comparison of box lengths\nbox area Lx·Ly, replicate mean ± std, 14.4 nm vs its 18.0 nm clone", loc="left", fontsize=17)
    style(ax)
    fig.savefig(out / "area_mean_overlay.png", dpi=200)
    plt.close(fig)

    # one panel per method, every replicate of both boxes
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True, constrained_layout=True)
    for ax, method in zip(axs, ("FBP", "HP")):
        for name in ORDER:
            if CASES[name][2] != method:
                continue
            for r, g in data[name].groupby("replicate"):
                ax.plot(g.time_ns, g.area_nm2, color=CASES[name][3], lw=1.0, alpha=0.5)
        ax.axvline(t_npt, color="0.4", lw=0.8, ls="--")
        ax.set_title(f"NaCl, {method}: box area of every replicate, both box lengths", loc="left", fontsize=17)
        ax.set_xlabel("time (ns, NPT + production)")
        ax.set_ylim(ymin, ymax)
        style(ax)
    axs[0].set_ylabel("box area Lx·Ly (nm²)")
    handles = [plt.Line2D([], [], color=c, lw=2.5, label=f"{lab} (n={'/'.join(str(data[n].replicate.nunique()) for n in ORDER if CASES[n][4] == lab)} reps, FBP/HP)")
               for c, lab in ((ORANGE, "18.0 nm"), (BLUE, "14.4 nm"))]
    handles.append(plt.Line2D([], [], color="0.4", lw=0.8, ls="--", label="end of NPT"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 0.95), frameon=False, fontsize=13)
    fig.savefig(out / "area_timeseries.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # one small panel per replicate, both boxes overlaid, per method
    for method in ("FBP", "HP"):
        names = [n for n in ORDER if CASES[n][2] == method]
        reps = sorted(set.intersection(*[set(data[n].replicate.unique()) for n in names]))
        nc = 5 if len(reps) > 6 else 3
        nr = -(-len(reps) // nc)
        fig, axs = plt.subplots(nr, nc, figsize=(4.3 * nc, 3.3 * nr), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
        for ax, r in zip(axs.flat, reps):
            for n in names:
                g = data[n][data[n].replicate == r]
                ax.plot(g.time_ns, g.area_nm2, color=CASES[n][3], lw=0.9)
            ax.axvline(t_npt, color="0.4", lw=0.6, ls="--")
            ax.set_title(f"r{r}", fontsize=16, loc="left")
            ax.set_ylim(ymin, ymax)
            ax.tick_params(labelsize=14)
            style(ax)
        for ax in axs.flat[len(reps):]:
            ax.axis("off")
        fig.supxlabel("time (ns, NPT + production)", fontsize=19)
        fig.supylabel("box area Lx·Ly (nm²)", fontsize=19)
        fig.suptitle(f"NaCl (3.5 mol/kg), {method}: comparison of box lengths (14.4 vs 18.0 nm), box area Lx·Ly of every replicate", fontsize=19, x=0.01, ha="left")
        fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=lab) for c, lab in ((ORANGE, "18.0 nm"), (BLUE, "14.4 nm"))],
                   loc="upper right", frameon=False, fontsize=14)
        fig.savefig(out / f"area_per_replicate_{method}.png", dpi=200)
        plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
