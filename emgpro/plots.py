import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import calibration as K

COLORS = ["#2a6fdb", "#e0732c", "#3a9e5c", "#c53d5a", "#7a5cc7",
          "#8c6d1f", "#d16fb3", "#5f6b7a", "#1fa3a3"]


def reliability_diagram(curves, path, title="Reliability diagram"):
    """curves: list of (label, conf, correct)."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="#999", lw=1, label="perfect")
    for (lab, cf, ok), c in zip(curves, COLORS):
        r = K.reliability_cc(cf, ok)
        m = r["count"] >= 20  # hide bins too small to estimate accuracy
        ax.plot(r["conf"][m], r["acc"][m], "o-", c=c, ms=4,
                label=f"{lab} (ECE {K.ece_cc(cf, ok):.3f})")
    ax.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1), title=title)
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def risk_coverage_plot(curves, path, title="Risk-coverage"):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for (lab, cf, ok), c in zip(curves, COLORS):
        cov, risk = K.risk_coverage_cc(cf, ok)
        ax.plot(cov, risk, c=c, lw=1.6, label=f"{lab} (AURC {risk.mean():.3f})")
    ax.set(xlabel="coverage (fraction of windows acted on)",
           ylabel="risk (error rate on accepted windows)", title=title, xlim=(0, 1))
    ax.set_ylim(bottom=0); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


FAMILY_STYLE = {"uniform": ("#5f6b7a", "o", "uniform threshold (reversibility-blind)"),
                "reversible": ("#2a6fdb", "s", "reversibility-aware threshold"),
                "tentative": ("#e0732c", "^", "reversibility-aware + tentative/undo"),
                "escalate": ("#3a9e5c", "D", "tentative + ask user (irreversible, low conf.)")}


def tradeoff_curves(df, path, model, conditions):
    """x: share of correct proposals abandoned; y: share of wrong irreversible
    proposals that were executed.  Lower-left is better."""
    panels = [(c, "cal") for c in conditions]
    if ((df.condition == "clean") & (df.probs == "raw")).any():
        panels.insert(1, ("clean", "raw"))
    n = len(panels)
    ncol = min(n, 4); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.3 * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("irreversible errors per minute", fontsize=9)
    axes = axes.flat
    for ax, (cond, pt) in zip(axes, panels):
        d = df[(df.condition == cond) & (df.probs == pt)]
        for fam, (c, mk, lab) in FAMILY_STYLE.items():
            g = d[d.family == fam].groupby("param")[["wrongful_abandon", "irrev_errors_per_min"]].mean()
            if len(g):
                g = g.sort_values("wrongful_abandon")
                ax.plot(g.wrongful_abandon, g.irrev_errors_per_min, marker=mk, c=c, ms=4, lw=1.4, label=lab)
        ax.set_title(f"{cond}" + (" (uncalibrated)" if pt == "raw" else ""), fontsize=10)
        ax.set_xlabel("correct proposals abandoned", fontsize=9)
        ax.grid(alpha=.3); ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"Confirm/abandon trade-off ({model}); lower-left is better", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def lowconf_breakdown(ev, path, model, low_conf):
    """Share of LOW-confidence proposals confirmed, by reversibility x correctness."""
    ev = ev[ev.conf0 < low_conf]
    fams = [f for f in FAMILY_STYLE if f in set(ev.family)]
    groups = [("reversible, correct", True, True), ("reversible, wrong", True, False),
              ("irreversible, correct", False, True), ("irreversible, wrong", False, False)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.8 / max(1, len(fams))
    for j, fam in enumerate(fams):
        d = ev[ev.family == fam]
        vals, ns = [], []
        for _, rv, cr in groups:
            g = d[(d.reversible == rv) & (d.correct == cr)]
            vals.append((g.decision == "confirm").mean() if len(g) else np.nan); ns.append(len(g))
        x = np.arange(len(groups)) + j * w
        c, _, lab = FAMILY_STYLE[fam]
        ax.bar(x, vals, w * 0.9, color=c, label=f"{lab}: {d.policy.iloc[0] if len(d) else ''}")
        for xi, v, n_ in zip(x, vals, ns):
            ax.text(xi, (0 if np.isnan(v) else v) + 0.02, f"n={n_}", ha="center", fontsize=6)
    ax.set_xticks(np.arange(len(groups)) + w * (len(fams) - 1) / 2)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set(ylabel="share confirmed", ylim=(0, 1.1),
           title=f"Low-confidence proposals (p < {low_conf}), all test conditions ({model})")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=1)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def bbt_bars(df, path, model):
    """Stacked outcome bars per condition x controller."""
    outs = ["bbt_success", "bbt_success_wrong_grip", "bbt_miss", "bbt_stuck",
            "bbt_premature", "bbt_drop"]
    cols = ["#3a9e5c", "#9fd3a8", "#c9ced6", "#8f99a8", "#e0b03c", "#c53d5a"]
    d = df[df.model == model].groupby(["condition", "controller"])[outs].mean()
    conds = list(dict.fromkeys(df.condition)); ctrls = list(dict.fromkeys(df.controller))
    fig, ax = plt.subplots(figsize=(max(8, len(conds) * 1.6), 4.8))
    w = 0.8 / len(ctrls)
    for j, ct in enumerate(ctrls):
        x = np.arange(len(conds)) + j * w
        bottom = np.zeros(len(conds))
        for o, c in zip(outs, cols):
            v = np.array([d.loc[(cd, ct), o] if (cd, ct) in d.index else 0 for cd in conds])
            ax.bar(x, v, w * 0.92, bottom=bottom, color=c,
                   label=o.replace("bbt_", "") if j == 0 else None)
            bottom += v
        for xi in x:
            ax.text(xi, 1.01, ct.replace("_", "\n"), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(len(conds)) + w * (len(ctrls) - 1) / 2)
    ax.set_xticklabels(conds, rotation=20)
    ax.set(ylabel="fraction of trials", ylim=(0, 1.12),
           title=f"Simulated Box & Blocks outcomes ({model})")
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
