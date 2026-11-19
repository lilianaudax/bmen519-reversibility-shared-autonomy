"""Running a study over many subjects.

  * subject selection:  explicit ids, or "all" = every subject found under
                        --data-dir that has all required exercise files
  * per-subject cache:  each subject's results are written to
                        <out>/per_subject/S<n>_<table>.csv.gz as soon as that
                        subject finishes, so a crash or Ctrl-C loses at most
                        the subjects in progress, and re-running skips
                        finished subjects (use --force to recompute)
  * parallelism:        --jobs N runs N subjects at once in separate processes
                        (each needs roughly 2-3 GB of RAM for DB2 E1+E2)
"""
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from . import data as D


def add_args(ap):
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--subjects", nargs="+", default=["all"],
                    help='subject ids, or "all" (default) for every subject found')
    ap.add_argument("--exercises", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--jobs", type=int, default=1, help="subjects processed in parallel")
    ap.add_argument("--force", action="store_true", help="recompute cached subjects")


def resolve_subjects(arg, data_dir, exercises):
    available = D.discover_subjects(data_dir, exercises)
    if [s.lower() for s in arg] == ["all"]:
        subjects = available
    else:
        subjects = sorted({int(s) for s in arg})
        missing = [s for s in subjects if s not in available]
        if missing:
            raise SystemExit(f"no complete E{exercises} files for subject(s) {missing} under {data_dir}")
    if not subjects:
        raise SystemExit(f"no subjects with exercises {exercises} found under {data_dir}")
    return subjects


def _paths(out, subj, tables):
    d = os.path.join(out, "per_subject")
    return {t: os.path.join(d, f"S{subj}_{t}.csv.gz") for t in tables}, \
        os.path.join(d, f"S{subj}_{'+'.join(tables)}.done")


def _is_cached(out, subj, tables, key):
    """Cached only if every table exists and was made with the same settings."""
    paths, done = _paths(out, subj, tables)
    if not os.path.exists(done) or not all(os.path.exists(p) for p in paths.values()):
        return False
    return open(done).read().splitlines()[0] == key


def _save(out, subj, tables, result, key):
    paths, done = _paths(out, subj, tables)
    for t in tables:
        tmp = paths[t] + ".tmp"
        result[t].to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, paths[t])
    open(done, "w").write(key + "\n" + time.strftime("%Y-%m-%d %H:%M:%S\n"))


def _timed(fn, subj):
    t0 = time.time()
    return fn(subj), time.time() - t0


def run_subjects(fn, subjects, out, tables, key, jobs=1, force=False):
    """fn(subject) -> {table_name: DataFrame}.  Returns {table_name: DataFrame}
    concatenated over all requested subjects (cached + newly computed).
    key: a string describing the settings (models, conditions, ...); a cached
    subject made with different settings is recomputed."""
    os.makedirs(os.path.join(out, "per_subject"), exist_ok=True)
    todo = [s for s in subjects if force or not _is_cached(out, s, tables, key)]
    cached = len(subjects) - len(todo)
    print(f"{len(subjects)} subject(s): {cached} cached, {len(todo)} to run"
          f"{f' ({jobs} in parallel)' if jobs > 1 and todo else ''}", flush=True)
    failed = []
    if jobs <= 1:
        for k, s in enumerate(todo, 1):
            try:
                res, dt = _timed(fn, s)
                _save(out, s, tables, res, key)
                print(f"[{k}/{len(todo)}] subject {s} done in {dt / 60:.1f} min", flush=True)
            except Exception:
                traceback.print_exc(); failed.append(s)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_timed, fn, s): s for s in todo}
            for k, f in enumerate(as_completed(futs), 1):
                s = futs[f]
                try:
                    res, dt = f.result()
                    _save(out, s, tables, res, key)
                    print(f"[{k}/{len(todo)}] subject {s} done in {dt / 60:.1f} min", flush=True)
                except Exception:
                    traceback.print_exc(); failed.append(s)
    if failed:
        print(f"WARNING: subject(s) {sorted(failed)} failed and are left out", flush=True)
    done = [s for s in subjects if s not in failed]
    if not done:
        raise SystemExit("every subject failed")
    return {t: pd.concat([pd.read_csv(_paths(out, s, tables)[0][t]) for s in done],
                         ignore_index=True) for t in tables}, done
