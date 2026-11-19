"""Sensitivity analysis: do the conclusions depend on the assumed numbers?

  python scripts/run_sensitivity.py --data-dir data/real_data --out results_real --jobs 4

One factor at a time is varied around its default (all others at default),
for the selected policies (uniform tau=0.5 as the fixed reference; reversible,
tentative and escalate at lam=2), on every subject x model x condition.

Factors
  drop_cost        cost of an irreversible error (opening while holding);
                   regrip cost = drop_cost / 2.  Sets the Bayes thresholds.
  lam              cost of abandoning a correct action (miss cost)
  lift_ms          time after closing before a grasp counts as holding
                   (time-dependent reversibility; 0 = irreversible at once)
  p_confirm        escalate: P(confirmation detected | user wants it)
  p_false_confirm  escalate: P(confirmation detected | user does not)
  answer_ms        escalate: prompt-to-answer time
  persist_ms       escalate: how long a request must persist before a prompt

Outcomes are task-level and do not depend on the assumed costs:
simulated Box & Blocks success / drop / stuck, irreversible errors per
minute, prompts per minute.  (The trial's own "holding" rule is fixed at
300 ms; lift_ms only changes what the controller believes.)

Outputs (--out):
  per_subject/S<n>_sensitivity.csv.gz   cache
  sensitivity.csv                      every subject x model x condition x setting
  sensitivity_summary.md               tables: mean over subjects and conditions
  plots/sensitivity_<model>.png        one column per factor
"""
import argparse
import contextlib
import functools
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from emgpro import calibration as K  # noqa: E402
from emgpro import commit as CM  # noqa: E402
from emgpro import commit_eval as E  # noqa: E402
from emgpro import config as C  # noqa: E402
from emgpro import corruptions as X  # noqa: E402
from emgpro import data as D  # noqa: E402
from emgpro import models as M  # noqa: E402
from emgpro import runner as R  # noqa: E402

MS = 1000 * C.STEP / C.FS   # ms per decision window (50)

DEFAULT = dict(drop_cost=20.0, lam=2.0, lift_ms=300, p_confirm=0.9,
               p_false_confirm=0.05, answer_ms=600, persist_ms=500)
FACTORS = {
    "drop_cost": [5, 10, 20, 40, 80],
    "lam": [0.5, 1, 2, 4, 8],
    "lift_ms": [0, 150, 300, 600],
    "p_confirm": [0.6, 0.75, 0.9, 0.99],
    "p_false_confirm": [0.0, 0.05, 0.1, 0.2],
    "answer_ms": [300, 600, 1000, 1500],
    "persist_ms": [200, 500, 800],
}
ESC_FACTORS = {"p_confirm", "p_false_confirm", "answer_ms", "persist_ms"}
BAYES = ("reversible", "tentative", "escalate")
UNIFORM_TAU = 0.5
METRICS = ["bbt_success", "bbt_drop", "bbt_stuck", "irrev_errors_per_min", "asks_per_min",
           "wrongful_abandon"]
LABELS = {"bbt_success": "task success", "bbt_drop": "dropped", "bbt_stuck": "stuck",
          "irrev_errors_per_min": "irrev. errors / min", "asks_per_min": "prompts / min",
          "wrongful_abandon": "correct abandoned"}


def settings():
    """(factor, value, family, setting dict); the all-default setting once."""
    out = [("reference", np.nan, "uniform", dict(DEFAULT))]
    for fam in BAYES:
        out.append(("default", np.nan, fam, dict(DEFAULT)))
    for f, vals in FACTORS.items():
        for v in vals:
            if v == DEFAULT[f]:
                continue
            fams = ("escalate",) if f in ESC_FACTORS else BAYES
            for fam in fams:
                out.append((f, v, fam, {**DEFAULT, f: v}))
    return out


@contextlib.contextmanager
def patched(s):
    """Temporarily set the module-level costs and lift time."""
    old = (C.COSTS.drop, C.COSTS.regrip, C.CTRL.lift_windows)
    C.COSTS.drop, C.COSTS.regrip = s["drop_cost"], s["drop_cost"] / 2
    C.CTRL.lift_windows = int(round(s["lift_ms"] / MS))
    try:
        yield
    finally:
        C.COSTS.drop, C.COSTS.regrip, C.CTRL.lift_windows = old


def build(fam, s):
    if fam == "uniform":
        return CM.CommitController("uniform", tau=UNIFORM_TAU)
    esc = replace(C.ESC, p_confirm=s["p_confirm"], p_false_confirm=s["p_false_confirm"],
                  answer_windows=int(round(s["answer_ms"] / MS)),
                  persist_windows=int(round(s["persist_ms"] / MS)))
    return CM.CommitController(fam, lam=s["lam"], esc=esc)


def process_subject(subj, data_dir, exercises, models, conditions, model_jobs):
    recs = [D.load_recording(p) for p in D.find_subject_files(data_dir, subj, exercises)]
    tr = D.make_windows(recs, C.TRAIN_REPS)
    ca = D.make_windows(recs, C.CALIB_REPS)
    Xb, yb = M.balance_rest(tr.X, tr.y)
    tests = {c: D.make_windows(recs, C.TEST_REPS, keep_other=True,
                               emg_override=[X.apply(c, r.emg, seed=subj) for r in recs])
             for c in conditions}
    del recs
    grid = settings()
    rows = []
    for mname in models:
        model = M.make_model(mname, n_jobs=model_jobs).fit(Xb, yb)
        cal = K.BCTS().fit(M.predict_proba_full(model, ca.X), ca.y)
        for cond, w in tests.items():
            q = cal.transform(M.predict_proba_full(model, w.X))
            streams = E.build_streams(w.y, w.t, w.rec, w.rep)
            for factor, value, fam, s in grid:
                with patched(s):
                    ev, outc, minutes = E.run_policy(q, streams, build(fam, s), seed=subj)
                    r = dict(subject=subj, model=mname, condition=cond, factor=factor,
                             value=value, family=fam)
                    r.update(E.summarize(ev, outc, minutes))
                rows.append(r)
    return {"sensitivity": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
def expand_defaults(df):
    """Attach the all-default rows to every factor at its default value, so
    each factor has a complete curve."""
    base = df[df.factor == "default"]
    parts = [df[~df.factor.isin(["default"])]]
    for f in FACTORS:
        fams = ("escalate",) if f in ESC_FACTORS else BAYES
        parts.append(base[base.family.isin(fams)].assign(factor=f, value=DEFAULT[f]))
    return pd.concat(parts, ignore_index=True)


def summary_tables(df):
    """Per model: mean over conditions then subjects; plus, per setting, the
    share of subjects for which the policy beats uniform on success and drops."""
    per_subj = df.groupby(["model", "factor", "value", "family", "subject"], dropna=False)[METRICS].mean()
    ref = per_subj.xs("reference", level="factor").xs("uniform", level="family").droplevel("value")
    out = {}
    for mname in df.model.unique():
        ps = per_subj.xs(mname, level="model")
        rf = ref.xs(mname, level="model")
        mean = ps.groupby(["factor", "value", "family"], dropna=False).mean()
        joined = ps.join(rf, on="subject", rsuffix="_uni")
        better = joined.assign(
            beats_uniform_success=joined.bbt_success > joined.bbt_success_uni,
            fewer_drops_than_uniform=joined.bbt_drop < joined.bbt_drop_uni,
        ).groupby(["factor", "value", "family"], dropna=False)[
            ["beats_uniform_success", "fewer_drops_than_uniform"]].mean()
        out[mname] = (mean.join(better), rf.mean())
    return out


def plot(df, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from emgpro.plots import FAMILY_STYLE

    d = df[df.model == model]
    ps = d.groupby(["factor", "value", "family", "subject"], dropna=False)[METRICS].mean()
    mean = ps.groupby(["factor", "value", "family"], dropna=False).mean()
    sem = ps.groupby(["factor", "value", "family"], dropna=False).sem()
    uni = ps.xs("reference", level="factor").xs("uniform", level="family").mean()
    mets = ["bbt_success", "bbt_drop", "bbt_stuck", "irrev_errors_per_min", "asks_per_min"]
    facs = list(FACTORS)
    fig, axes = plt.subplots(len(mets), len(facs), figsize=(2.5 * len(facs), 2.0 * len(mets)),
                             sharey="row", squeeze=False)
    for j, f in enumerate(facs):
        for i, mt in enumerate(mets):
            ax = axes[i, j]
            for fam in ("uniform",) + BAYES:
                if fam == "uniform":
                    ax.axhline(uni[mt], c=FAMILY_STYLE[fam][0], ls="--", lw=1)
                    continue
                if (f, fam) not in {(a, c) for a, _, c in mean.index}:
                    continue
                m = mean.xs(f, level="factor").xs(fam, level="family")[mt].sort_index()
                e = sem.xs(f, level="factor").xs(fam, level="family")[mt].reindex(m.index)
                c, mk, _ = FAMILY_STYLE[fam]
                ax.errorbar(m.index, m.values, yerr=e.values, c=c, marker=mk, ms=3, lw=1.2, capsize=2)
            ax.axvline(DEFAULT[f], c="#999", ls=":", lw=1)
            ax.grid(alpha=.3)
            if f == "drop_cost" or f == "lam":
                ax.set_xscale("log")
            if i == len(mets) - 1:
                ax.set_xlabel(f, fontsize=9)
            if j == 0:
                ax.set_ylabel(LABELS[mt], fontsize=9)
    handles = [plt.Line2D([], [], c=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1],
                          ls="--" if f == "uniform" else "-", label=FAMILY_STYLE[f][2])
               for f in ("uniform",) + BAYES]
    fig.suptitle(f"Sensitivity ({model}): mean ± s.e.m. over subjects, all conditions; "
                 "dotted = default, dashed = uniform(tau=0.5)", fontsize=10, y=0.995)
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    R.add_args(ap)
    ap.add_argument("--models", nargs="+", default=["lda", "rf"])
    ap.add_argument("--conditions", nargs="+", default=X.CONDITIONS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)

    subjects = R.resolve_subjects(a.subjects, a.data_dir, a.exercises)
    fn = functools.partial(process_subject, data_dir=a.data_dir, exercises=a.exercises,
                           models=a.models, conditions=a.conditions,
                           model_jobs=1 if a.jobs > 1 else -1)
    key = (f"exercises={a.exercises} models={a.models} conditions={a.conditions} "
           f"factors={FACTORS} default={DEFAULT} esc={C.ESC}")
    res, subjects = R.run_subjects(fn, subjects, a.out, ["sensitivity"], key, a.jobs, a.force)
    df = res["sensitivity"]
    df = df[df.model.isin(a.models) & df.condition.isin(a.conditions)]
    df.to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
    full = expand_defaults(df)

    for mname in a.models:
        plot(full, os.path.join(a.out, "plots", f"sensitivity_{mname}.png"), mname)

    cols = ["bbt_success", "bbt_drop", "bbt_stuck", "irrev_errors_per_min", "asks_per_min",
            "beats_uniform_success", "fewer_drops_than_uniform"]
    tabs = summary_tables(full)
    with open(os.path.join(a.out, "sensitivity_summary.md"), "w") as f:
        f.write(f"# Sensitivity analysis ({len(subjects)} subjects, conditions: {a.conditions})\n\n")
        f.write(f"Defaults: {DEFAULT}.  Values are means over conditions, then subjects.  "
                "beats_uniform_success / fewer_drops_than_uniform = share of subjects for which "
                f"the policy beats uniform(tau={UNIFORM_TAU}) on that subject.\n\n")
        for mname, (t, uni) in tabs.items():
            f.write(f"## {mname}\n\nuniform(tau={UNIFORM_TAU}) reference: "
                    + ", ".join(f"{c}={uni[c]:.3f}" for c in METRICS) + "\n\n")
            t = t.drop(index="reference", level="factor", errors="ignore")
            f.write(t[cols].round(3).to_markdown() + "\n\n")
    print(open(os.path.join(a.out, "sensitivity_summary.md")).read()[:3000])


if __name__ == "__main__":
    main()
