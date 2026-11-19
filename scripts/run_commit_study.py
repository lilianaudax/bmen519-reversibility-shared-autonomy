"""Main study: confirm or abandon low-confidence actions, using reversibility.

  python scripts/run_commit_study.py --data-dir data/real_data --out results_real
  python scripts/run_commit_study.py --data-dir data/real_data --subjects 1 2 3 --jobs 3

--subjects defaults to "all" (every subject under --data-dir with E1 and E2).
Each subject's results are cached in <out>/per_subject/, so adding new subject
files and re-running only processes the new ones; the tables and plots are
always rebuilt from all requested subjects.

For every subject x model x condition x probability type (calibrated / raw),
each policy in commit.policy_grid() is run on task streams built from the test
repetitions.  Policy parameters for the headline table are selected on the
calibration repetition (clean, calibrated), so the test repetitions are never
used for tuning.

Outputs (--out):
  per_subject/              cached per-subject sweep + event tables
  commit_sweep.csv          every policy setting, every condition, every subject
  commit_selected.csv       selected setting per policy family, mean over subjects
  commit_selected_by_subject.csv   the same, one row per subject (for stats)
  commit_summary.md         headline tables (mean, mean +/- sd, paired tests)
  plots/tradeoff_<model>.png   irreversible errors vs wrongful abandonment
  plots/lowconf_<model>.png    what each policy does with low-confidence proposals
"""
import argparse
import functools
import os
import sys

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
from emgpro import plots as P  # noqa: E402
from emgpro import runner as R  # noqa: E402

# every simulated condition, incl. fatigue and signal loss (dropout, liftoff)
DEFAULT_CONDS = X.CONDITIONS
EVENT_COLS = ["subject", "model", "condition", "probs", "family", "policy",
              "action", "reversible", "correct", "decision", "conf0", "tentative", "undone", "asked"]
BAYES_FAMILIES = ("reversible", "tentative", "escalate")
SELECTED_REV = {f"{f}(lam={E.EVAL_MISS_COST:g})" for f in BAYES_FAMILIES}


def process_subject(subj, data_dir, exercises, models, conditions, model_jobs):
    grid = CM.policy_grid()
    recs = [D.load_recording(p) for p in D.find_subject_files(data_dir, subj, exercises)]
    tr = D.make_windows(recs, C.TRAIN_REPS)
    ca = D.make_windows(recs, C.CALIB_REPS)
    ca_stream = D.make_windows(recs, C.CALIB_REPS, keep_other=True)
    Xb, yb = M.balance_rest(tr.X, tr.y)
    tests = {c: D.make_windows(recs, C.TEST_REPS, keep_other=True,
                               emg_override=[X.apply(c, r.emg, seed=subj) for r in recs])
             for c in conditions}
    del recs
    rows, ev_rows = [], []
    for mname in models:
        model = M.make_model(mname, n_jobs=model_jobs).fit(Xb, yb)
        cal = K.BCTS().fit(M.predict_proba_full(model, ca.X), ca.y)
        runs = [("calib", "cal", ca_stream)] + [(c, "cal", w) for c, w in tests.items()]
        if "clean" in tests:
            runs.append(("clean", "raw", tests["clean"]))
        for cond, ptype, w in runs:
            p = M.predict_proba_full(model, w.X)
            q = cal.transform(p) if ptype == "cal" else p
            streams = E.build_streams(w.y, w.t, w.rec, w.rep)
            for family, pol in grid:
                ev, outc, minutes = E.run_policy(q, streams, pol, seed=subj)
                r = dict(subject=subj, model=mname, condition=cond, probs=ptype,
                         family=family, policy=pol.name,
                         param=pol.tau if family == "uniform" else pol.lam)
                r.update(E.summarize(ev, outc, minutes))
                rows.append(r)
                # keep events only for policies that can be selected later
                if not ev.empty and cond != "calib" and (family == "uniform" or pol.name in SELECTED_REV):
                    ev = ev.assign(subject=subj, model=mname, condition=cond, probs=ptype,
                                   family=family, policy=pol.name)
                    ev_rows.append(ev[EVENT_COLS])
    events = pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame(columns=EVENT_COLS)
    return {"sweep": pd.DataFrame(rows), "events": events}


def select_operating_points(df, models):
    """reversibility-aware: lam = the true cost of abandoning a correct action
    (Bayes rule, nothing tuned).  uniform: the largest tau whose wrongful-
    abandonment rate on the calibration repetition (mean over subjects) is no
    worse than reversible(lam) -> comparison at equal abandonment."""
    calib = df[(df.condition == "calib") & (df.probs == "cal")]
    sel_rows = []
    for mname in models:
        cm = calib[calib.model == mname]
        for fam in BAYES_FAMILIES:
            pol = f"{fam}(lam={E.EVAL_MISS_COST:g})"
            sel_rows.append(dict(model=mname, family=fam, policy=pol,
                                 calib_wrongful_abandon=cm[cm.policy == pol].wrongful_abandon.mean()))
        target = next(r["calib_wrongful_abandon"] for r in sel_rows
                      if r["model"] == mname and r["family"] == "reversible")
        u = cm[cm.family == "uniform"].groupby(["policy", "param"]).wrongful_abandon.mean().reset_index()
        ok = u[u.wrongful_abandon <= target + 0.01]
        best = ok.sort_values("param").iloc[-1] if len(ok) else u.sort_values("param").iloc[0]
        sel_rows.append(dict(model=mname, family="uniform", policy=best.policy,
                             calib_wrongful_abandon=best.wrongful_abandon))
    return pd.DataFrame(sel_rows)


HEADLINE = ["irrev_errors_per_min", "wrongful_abandon", "eval_cost_per_min", "bbt_success", "bbt_drop",
            "bbt_stuck", "asks_per_min"]


def mean_sd_table(picked):
    g = picked.groupby(["model", "condition", "probs", "family"], sort=False)[HEADLINE]
    m, s = g.mean(), g.std()
    out = m.copy().astype(object)
    for c in HEADLINE:
        out[c] = [f"{a:.3f} ± {b:.3f}" if np.isfinite(b) else f"{a:.3f}" for a, b in zip(m[c], s[c])]
    out.insert(0, "n", g.size())
    return out


def paired_tests(picked, min_n=6):
    """Per model x condition: reversible / tentative vs uniform, paired over
    subjects (Wilcoxon signed-rank).  Needs >= min_n subjects."""
    from scipy.stats import wilcoxon
    rows = []
    base = picked[picked.probs == "cal"]
    for (mname, cond), d in base.groupby(["model", "condition"], sort=False):
        piv = {c: d.pivot_table(index="subject", columns="family", values=c) for c in HEADLINE}
        for fam in BAYES_FAMILIES:
            r = dict(model=mname, condition=cond, comparison=f"{fam} - uniform")
            for c in HEADLINE:
                pv = piv[c]
                if fam not in pv or "uniform" not in pv:
                    continue
                diff = (pv[fam] - pv["uniform"]).dropna()
                r["n"] = len(diff)
                r[f"{c} diff"] = diff.median() if len(diff) else np.nan
                r[f"{c} p"] = (wilcoxon(diff).pvalue if len(diff) >= min_n and np.any(diff != 0)
                               else np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    R.add_args(ap)
    ap.add_argument("--models", nargs="+", default=["lda", "rf"])
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)

    subjects = R.resolve_subjects(a.subjects, a.data_dir, a.exercises)
    fn = functools.partial(process_subject, data_dir=a.data_dir, exercises=a.exercises,
                           models=a.models, conditions=a.conditions,
                           model_jobs=1 if a.jobs > 1 else -1)
    key = (f"exercises={a.exercises} models={a.models} conditions={a.conditions} "
           f"policies={[pol.name for _, pol in CM.policy_grid()]} esc={C.ESC}")
    res, subjects = R.run_subjects(fn, subjects, a.out, ["sweep", "events"], key, a.jobs, a.force)
    df, events = res["sweep"], res["events"]
    df = df[df.model.isin(a.models) & df.condition.isin(a.conditions + ["calib"])]
    events = events[events.model.isin(a.models) & events.condition.isin(a.conditions)]
    df.to_csv(os.path.join(a.out, "commit_sweep.csv"), index=False)

    sel = select_operating_points(df, a.models)
    chosen = set(zip(sel.model, sel.policy))
    test = df[df.condition != "calib"]
    picked = test[[(m, p) in chosen for m, p in zip(test.model, test.policy)]]
    cols = ["wrongful_abandon", "irrev_wrong_confirmed", "rev_wrong_confirmed",
            "low_wrongful_abandon", "low_irrev_wrong_confirmed", "low_rev_wrong_confirmed",
            "irrev_errors_per_min", "latency_ms", "eval_cost_per_min",
            "bbt_success", "bbt_drop", "bbt_stuck", "bbt_miss",
            "asks_per_min", "ask_share_irrev", "ask_user_confirmed"]
    picked.to_csv(os.path.join(a.out, "commit_selected_by_subject.csv"), index=False)
    table = picked.groupby(["model", "condition", "probs", "family", "policy"], sort=False)[cols].mean()
    table.to_csv(os.path.join(a.out, "commit_selected.csv"))

    for mname in a.models:
        P.tradeoff_curves(test[(test.model == mname)], os.path.join(a.out, "plots", f"tradeoff_{mname}.png"),
                          mname, a.conditions)
        ev_m = events[(events.model == mname) & (events.probs == "cal")]
        ev_m = ev_m[[(mname, p) in chosen for p in ev_m.policy]]
        ev_m = ev_m.assign(correct=ev_m.correct.astype(bool), reversible=ev_m.reversible.astype(bool))
        P.lowconf_breakdown(ev_m, os.path.join(a.out, "plots", f"lowconf_{mname}.png"), mname, E.LOW_CONF)

    tests = paired_tests(picked)
    with open(os.path.join(a.out, "commit_summary.md"), "w") as f:
        f.write(f"# Confirm vs abandon at low confidence ({len(subjects)} subject(s): {subjects})\n\n")
        f.write("Operating points (reversibility-aware: lam = miss cost; uniform: matched "
                "abandonment on calibration rep, mean over subjects):\n\n")
        f.write(sel.round(3).to_markdown(index=False) + "\n\n")
        f.write("## Headline metrics, mean ± sd over subjects\n\n")
        f.write(mean_sd_table(picked).to_markdown() + "\n\n")
        f.write("## Paired comparison vs uniform (median per-subject difference; Wilcoxon p, "
                "needs >= 6 subjects)\n\n")
        f.write((tests.round(4).to_markdown(index=False) if len(tests) else "n/a") + "\n\n")
        f.write("## All metrics at selected settings (mean over subjects)\n\n")
        f.write(table.round(3).to_markdown() + "\n")
    print(open(os.path.join(a.out, "commit_summary.md")).read())


if __name__ == "__main__":
    main()
