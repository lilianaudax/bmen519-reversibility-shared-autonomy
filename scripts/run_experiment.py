"""Full offline pipeline on Ninapro DB2 (classification, calibration, baseline
controllers, simulated Box & Blocks).

  python scripts/run_experiment.py --data-dir data/real_data --out results_real
  python scripts/run_experiment.py --data-dir data/real_data --subjects 1 2 3 --jobs 3

--subjects defaults to "all"; per-subject results are cached in
<out>/per_subject/ (see emgpro/runner.py), so re-runs only process new subjects.

Writes to --out:
  classification.csv   per subject x model x condition: accuracy, balanced
                       accuracy, NLL, ECE (raw/calibrated), AURC, risk@80%
  closed_loop.csv      per subject x model x condition x controller:
                       pseudo-online replay + simulated Box & Blocks metrics
  summary.md           mean (± sd) over subjects of the key numbers
  plots/               reliability diagrams, risk-coverage curves, BBT bars
                       (pooled over all subjects)
"""
import argparse
import functools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from emgpro import calibration as K  # noqa: E402
from emgpro import config as C  # noqa: E402
from emgpro import corruptions as X  # noqa: E402
from emgpro import data as D  # noqa: E402
from emgpro import models as M  # noqa: E402
from emgpro import plots as P  # noqa: E402
from emgpro import runner as R  # noqa: E402
from emgpro import simulate as S  # noqa: E402
from emgpro.decision import make_controllers  # noqa: E402


def process_subject(subj, data_dir, exercises, models, conditions, model_jobs):
    recs = [D.load_recording(p) for p in D.find_subject_files(data_dir, subj, exercises)]
    tr = D.make_windows(recs, C.TRAIN_REPS)
    ca = D.make_windows(recs, C.CALIB_REPS)
    Xb, yb = M.balance_rest(tr.X, tr.y)
    tests = {c: D.make_windows(recs, C.TEST_REPS, keep_other=True,
                               emg_override=[X.apply(c, r.emg, seed=subj) for r in recs])
             for c in conditions}
    del recs
    cls_rows, loop_rows, conf_parts = [], [], []
    for mname in models:
        model = M.make_model(mname, n_jobs=model_jobs).fit(Xb, yb)
        cal = K.BCTS().fit(M.predict_proba_full(model, ca.X), ca.y)
        for cond, te in tests.items():
            p_raw = M.predict_proba_full(model, te.X)
            q = cal.transform(p_raw)
            k = te.y != C.OTHER
            yk, pk, qk = te.y[k], p_raw[k], q[k]
            mv = yk != C.REST
            cls_rows.append(dict(
                subject=subj, model=mname, condition=cond,
                accuracy=(qk.argmax(1) == yk).mean(),
                balanced_accuracy=balanced_accuracy_score(yk, qk.argmax(1)),
                movement_accuracy=(qk[mv].argmax(1) == yk[mv]).mean(),
                nll_raw=K.nll(pk, yk), nll_cal=K.nll(qk, yk),
                ece_raw=K.ece(pk, yk), ece_cal=K.ece(qk, yk),
                aurc=K.aurc(qk, yk), risk_at_80=K.risk_at_coverage(qk, yk, .8),
                aurc_movements=K.aurc(qk[mv], yk[mv]),
                temperature=cal.T))
            # confidence + correctness per window, for pooled plots across subjects
            for ptype, pp in [("cal", qk)] + ([("raw", pk)] if cond == "clean" else []):
                conf_parts.append(pd.DataFrame(dict(
                    subject=subj, model=mname, condition=cond, probs=ptype,
                    conf=pp.max(1).astype(np.float32), correct=pp.argmax(1) == yk, movement=mv)))
            for ctrl in make_controllers():
                row = dict(subject=subj, model=mname, condition=cond, controller=ctrl.name)
                row.update(S.replay(q, te.y, te.t, te.rec, ctrl))
                row.update(S.box_and_blocks(q, te.y, te.t, te.rec, te.rep, ctrl))
                loop_rows.append(row)
    return {"classification": pd.DataFrame(cls_rows), "closed_loop": pd.DataFrame(loop_rows),
            "confidence": pd.concat(conf_parts, ignore_index=True)}


def mean_sd(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]
    m, s = g.mean(), g.std()
    out = m.round(3).astype(object)
    if len(df.subject.unique()) > 1:
        for c in cols:
            out[c] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(m[c], s[c])]
    return out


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
    key = f"exercises={a.exercises} models={a.models} conditions={a.conditions}"
    res, subjects = R.run_subjects(fn, subjects, a.out,
                                   ["classification", "closed_loop", "confidence"], key, a.jobs, a.force)
    keep = lambda d: d[d.model.isin(a.models) & d.condition.isin(a.conditions)]
    cls, loop, conf = (keep(res[t]) for t in ["classification", "closed_loop", "confidence"])
    cls.to_csv(os.path.join(a.out, "classification.csv"), index=False)
    loop.to_csv(os.path.join(a.out, "closed_loop.csv"), index=False)

    def curve(label, mname, cond, ptype, movements_only=False):
        d = conf[(conf.model == mname) & (conf.condition == cond) & (conf.probs == ptype)]
        if movements_only:
            d = d[d.movement.astype(bool)]
        return (label, d.conf.to_numpy(), d.correct.astype(bool).to_numpy())

    for mname in a.models:
        curves = [curve("clean, uncalibrated", mname, "clean", "raw")]
        curves += [curve(f"{c}, calibrated", mname, c, "cal") for c in ["clean", "combined"]
                   if c in a.conditions]
        P.reliability_diagram(curves, os.path.join(a.out, "plots", f"reliability_{mname}.png"),
                              f"Reliability ({mname}, {len(subjects)} subject(s) pooled)")
        # rest windows are easy and would flatten the curves
        rc = [curve(c, mname, c, "cal", movements_only=True) for c in a.conditions]
        P.risk_coverage_plot(rc, os.path.join(a.out, "plots", f"risk_coverage_{mname}.png"),
                             f"Risk-coverage, movement windows ({mname}, calibrated)")
        P.bbt_bars(loop, os.path.join(a.out, "plots", f"box_blocks_{mname}.png"), mname)

    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# Results ({len(subjects)} subject(s): {subjects}; mean ± sd over subjects)\n\n")
        f.write("## Classification\n\n")
        f.write(mean_sd(cls, ["model", "condition"],
                        ["balanced_accuracy", "movement_accuracy", "ece_raw", "ece_cal",
                         "aurc_movements"]).to_markdown() + "\n\n## Offline closed loop\n\n")
        f.write(mean_sd(loop, ["model", "condition", "controller"],
                        ["detect_rate", "latency_ms_median", "false_act_per_min_rest", "drop_rate",
                         "cost_per_min", "bbt_success", "bbt_drop", "bbt_transfers_per_min"]
                        ).to_markdown() + "\n")
    print(open(os.path.join(a.out, "summary.md")).read())


if __name__ == "__main__":
    main()
