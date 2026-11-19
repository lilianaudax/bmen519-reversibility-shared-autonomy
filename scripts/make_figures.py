"""Publication figures, rebuilt from the result CSVs (no data or models needed).

  python scripts/make_figures.py --results results_real --out figures

Fig 1  task outcomes (success / dropped / stuck / other) per policy and model
Fig 2  task success per signal condition: uniform vs reversible vs escalate
Fig 3  what each policy does with low-confidence proposals (RF)   [copied]
Fig 4  sensitivity of task success to drop cost, answer time, detection rate
Fig 5  calibration: reliability diagram (RF)                      [copied]
Fig S1-S2  confirm/abandon trade-off curves (RF, LDA)             [copied]
Fig S3  low-confidence breakdown (LDA)                            [copied]
Each figure is written as PNG (300 dpi) and, where drawn here, PDF.
"""
import argparse
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import run_sensitivity as SENS  # noqa: E402

FAM = ["uniform", "reversible", "tentative", "escalate"]
FAM_LABEL = {"uniform": "Uniform", "reversible": "Reversible", "tentative": "Tentative",
             "escalate": "Escalate"}
MODEL_LABEL = {"rf": "Random Forest", "lda": "LDA"}
COND_LABEL = {"clean": "Clean", "liftoff": "Lift-off", "motion": "Motion", "fatigue": "Fatigue",
              "gain_drift": "Gain drift", "dropout": "Dropout", "shift_half": "Half shift",
              "noise": "Noise", "shift_one": "Full shift", "combined": "Combined"}
C_GOOD, C_BAD, C_WARN, C_MUTED = "#4caf50", "#d9534f", "#f0ad4e", "#c8c8c8"
C_ACCENT, C_GREY = "#2a6fdb", "#8a8f98"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def fig_outcomes(df, out):
    d = df.groupby(["model", "family", "subject"])[["bbt_success", "bbt_drop", "bbt_stuck"]].mean()
    m = d.groupby(["model", "family"]).mean()
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
    for ax, model in zip(axes, ["rf", "lda"]):
        for i, f in enumerate(FAM):
            r = m.loc[(model, f)]
            parts = [(r.bbt_success, C_GOOD, "Success"), (r.bbt_drop, C_BAD, "Dropped"),
                     (r.bbt_stuck, C_WARN, "Stuck"),
                     (1 - r.bbt_success - r.bbt_drop - r.bbt_stuck, C_MUTED, "Missed / other")]
            left = 0
            for v, c, lab in parts:
                ax.barh(i, v, left=left, color=c, height=0.7, label=lab if (i == 0 and model == "rf") else None)
                if v > 0.06 and c != C_MUTED:
                    ax.text(left + v / 2, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=8)
                left += v
        ax.set_yticks(range(len(FAM)), [FAM_LABEL[f] for f in FAM])
        ax.invert_yaxis()
        ax.set_title(MODEL_LABEL[model], loc="left", fontsize=10, fontweight="bold")
    axes[-1].set_xlim(0, 1)
    axes[-1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[-1].set_xlabel("Share of simulated Box and Blocks trials (mean of subjects over all conditions)")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig1_task_outcomes")


def fig_conditions(df, out):
    d = df.groupby(["model", "condition", "family"]).bbt_success.mean()
    order = d.loc["rf"].xs("escalate", level="family").sort_values(ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), sharey=True)
    for ax, model in zip(axes, ["rf", "lda"]):
        for i, c in enumerate(order):
            u, r, e = (d.loc[(model, c, f)] for f in ("uniform", "reversible", "escalate"))
            ax.plot([u, e], [i, i], color=C_GREY, alpha=0.4, lw=2, zorder=1)
            ax.scatter(r, i, facecolors="none", edgecolors=C_GREY, s=28, zorder=2,
                       label="Reversible only" if i == 0 else None)
            ax.scatter(u, i, color=C_MUTED, s=36, zorder=3, label="Uniform baseline" if i == 0 else None)
            ax.scatter(e, i, color=C_ACCENT, s=44, zorder=4, label="Escalate" if i == 0 else None)
        ax.set_yticks(range(len(order)), [COND_LABEL.get(c, c) for c in order])
        ax.set_xlim(0, 0.8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(MODEL_LABEL[model], loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Task success (mean of subjects)")
    axes[0].invert_yaxis()  # shared y axis: invert once (best condition on top)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "fig2_success_by_condition")


def fig_sensitivity(sens, out):
    full = SENS.expand_defaults(sens)
    ps = full.groupby(["model", "factor", "value", "family", "subject"], dropna=False).bbt_success.mean()
    mean = ps.groupby(["model", "factor", "value", "family"], dropna=False).mean()
    sem = ps.groupby(["model", "factor", "value", "family"], dropna=False).sem()
    uni = ps.xs("reference", level="factor").xs("uniform", level="family").groupby("model").mean()
    panels = [("drop_cost", "Assumed cost of a drop", ["reversible", "escalate"], True),
              ("answer_ms", "Confirmation answer time (ms)", ["escalate"], False),
              ("p_confirm", "Confirmation detection rate", ["escalate"], False)]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6), sharey="row")
    for row, model in enumerate(["rf", "lda"]):
        for col, (f, lab, fams, logx) in enumerate(panels):
            ax = axes[row, col]
            for fam in fams:
                mm = mean.loc[(model, f)].xs(fam, level="family").sort_index()
                ee = sem.loc[(model, f)].xs(fam, level="family").reindex(mm.index)
                ax.errorbar(mm.index, mm.values, yerr=ee.values, marker="o", ms=3, capsize=2, lw=1.5,
                            color=C_ACCENT if fam == "escalate" else C_GREY,
                            label="Escalate" if fam == "escalate" else "Reversible only")
            ax.axhline(uni[model], ls="--", lw=1, color="#555", label="Uniform baseline")
            ax.axvline(SENS.DEFAULT[f], ls=":", lw=1, color="#999")
            if logx:
                ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(lab)
            if col == 0:
                ax.set_ylabel(f"{MODEL_LABEL[model]}\ntask success")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig4_sensitivity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_real")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "commit_selected_by_subject.csv"))
    df = df[df.probs == "cal"]
    fig_outcomes(df, a.out)
    fig_conditions(df, a.out)
    fig_sensitivity(pd.read_csv(os.path.join(a.results, "sensitivity.csv")), a.out)
    copies = {"lowconf_rf.png": "fig3_low_confidence_rf.png",
              "reliability_rf.png": "fig5_reliability_rf.png",
              "tradeoff_rf.png": "figS1_tradeoff_rf.png",
              "tradeoff_lda.png": "figS2_tradeoff_lda.png",
              "lowconf_lda.png": "figS3_low_confidence_lda.png",
              "reliability_lda.png": "figS4_reliability_lda.png"}
    for src, dst in copies.items():
        p = os.path.join(a.results, "plots", src)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(a.out, dst))
    print("figures written to", a.out, ":", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
