"""Paired statistics across subjects for the main study.

  python scripts/run_stats.py --results results_real

Reads <results>/commit_selected_by_subject.csv (written by run_commit_study.py;
one row per subject x model x condition x policy family at the selected
operating points, calibrated probabilities) and compares policies within
subject (each subject is their own control).

Primary analysis (the headline claims): per model, each subject's outcome
averaged over all conditions; 4 comparisons x 5 outcomes, Holm-corrected
across all primary tests of both models.
  escalate - uniform, reversible - uniform, tentative - uniform, escalate - reversible
Secondary analysis: the same per condition for escalate - uniform and
escalate - reversible on success, drops and irreversible errors, Holm-corrected
within that family.  Plus a Friedman test across the 4 policies per model.

Tests: Wilcoxon signed-rank (two-sided; zero differences dropped; all-zero ->
p = 1).  Effect size: matched-pairs rank-biserial r (-1..1, sign = direction of
the difference).  Median difference with a 95% bootstrap CI (5000 resamples,
fixed seed).  Also: share of subjects for which the difference is in the
favourable direction.

Outputs: stats_primary.csv, stats_by_condition.csv, stats_summary.md
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

OUTCOMES = {  # name -> (label, higher is better?)
    "bbt_success": ("task success", True),
    "bbt_drop": ("dropped", False),
    "bbt_stuck": ("stuck", False),
    "irrev_errors_per_min": ("irreversible errors / min", False),
    "wrongful_abandon": ("correct proposals abandoned", False),
}
PRIMARY = [("escalate", "uniform"), ("reversible", "uniform"),
           ("tentative", "uniform"), ("escalate", "reversible")]
SECONDARY = [("escalate", "uniform"), ("escalate", "reversible")]
SECONDARY_OUT = ["bbt_success", "bbt_drop", "irrev_errors_per_min"]
FAMILIES = ["uniform", "reversible", "tentative", "escalate"]


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def boot_ci(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(d, (n, len(d)), replace=True), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def compare(a, b, higher_better):
    """a, b: per-subject Series aligned on subject."""
    d = (a - b).dropna().to_numpy()
    n = len(d)
    if n == 0:
        return {}
    p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
    lo, hi = boot_ci(d)
    better = (d > 0) if higher_better else (d < 0)
    return dict(n=n, mean_a=float(a.mean()), mean_b=float(b.mean()),
                median_diff=float(np.median(d)), ci_low=float(lo), ci_high=float(hi),
                rank_biserial=rank_biserial(d), share_better=float(better.mean()),
                share_worse=float(((d < 0) if higher_better else (d > 0)).mean()), p=p)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_real")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "commit_selected_by_subject.csv"))
    df = df[df.probs == "cal"]
    models = list(dict.fromkeys(df.model))

    # ---- primary: subject means over conditions ----------------------------
    subj = df.groupby(["model", "family", "subject"])[list(OUTCOMES)].mean()
    rows = []
    for m in models:
        for fa, fb in PRIMARY:
            for o, (lab, hb) in OUTCOMES.items():
                r = compare(subj.loc[(m, fa)][o], subj.loc[(m, fb)][o], hb)
                rows.append(dict(model=m, comparison=f"{fa} vs {fb}", outcome=o, **r))
    prim = pd.DataFrame(rows)
    prim["p_holm"] = holm(prim.p)
    prim.to_csv(os.path.join(a.results, "stats_primary.csv"), index=False)

    fried = []
    for m in models:
        for o in OUTCOMES:
            piv = subj.loc[m][o].unstack("family")[FAMILIES].dropna()
            st = friedmanchisquare(*[piv[f] for f in FAMILIES])
            fried.append(dict(model=m, outcome=o, n=len(piv), chi2=st.statistic, p=st.pvalue))
    fried = pd.DataFrame(fried)

    # ---- secondary: per condition ------------------------------------------
    cs = df.set_index(["model", "condition", "family", "subject"])
    rows = []
    for m in models:
        for c in dict.fromkeys(df.condition):
            for fa, fb in SECONDARY:
                for o in SECONDARY_OUT:
                    lab, hb = OUTCOMES[o]
                    r = compare(cs.loc[(m, c, fa)][o], cs.loc[(m, c, fb)][o], hb)
                    rows.append(dict(model=m, condition=c, comparison=f"{fa} vs {fb}",
                                     outcome=o, **r))
    sec = pd.DataFrame(rows)
    sec["p_holm"] = holm(sec.p)
    sec.to_csv(os.path.join(a.results, "stats_by_condition.csv"), index=False)

    # ---- summary -------------------------------------------------------------
    def table(d, keys):
        t = d[keys + ["n", "mean_a", "mean_b", "median_diff", "ci_low", "ci_high",
                      "rank_biserial", "share_better", "share_worse", "p_holm"]].copy()
        t["95% CI"] = [f"[{l:.3f}, {h:.3f}]" for l, h in zip(t.ci_low, t.ci_high)]
        t["p (Holm)"] = [fmt_p(p) for p in t.p_holm]
        t["sig"] = ["*" if p < 0.05 else "" for p in t.p_holm]
        return t.drop(columns=["ci_low", "ci_high", "p_holm"]).round(3)

    n_subj = df.subject.nunique()
    with open(os.path.join(a.results, "stats_summary.md"), "w") as f:
        f.write(f"# Paired statistics ({n_subj} subjects)\n\n")
        f.write("Wilcoxon signed-rank, two-sided; Holm correction within each table. "
                "mean_a / mean_b = the two policies' means; median_diff = median of a - b "
                "with 95% bootstrap CI; rank_biserial = effect size (-1..1); share_better = "
                "share of subjects where a is better than b; share_worse = where a is worse "
                "(the rest are ties).\n\n")
        f.write(f"## Primary: subject means over all conditions ({len(prim)} tests)\n\n")
        f.write(table(prim, ["model", "comparison", "outcome"]).to_markdown(index=False) + "\n\n")
        f.write("## Friedman test across the 4 policies\n\n")
        f.write(fried.assign(p=[fmt_p(p) for p in fried.p]).round(2).to_markdown(index=False) + "\n\n")
        f.write(f"## Secondary: per condition ({len(sec)} tests)\n\n")
        f.write(table(sec, ["model", "condition", "comparison", "outcome"]).to_markdown(index=False) + "\n")
    print(open(os.path.join(a.results, "stats_summary.md")).read()[:200])


if __name__ == "__main__":
    main()
