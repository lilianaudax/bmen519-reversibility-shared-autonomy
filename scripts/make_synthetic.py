"""Write synthetic DB2-format files for testing:  python scripts/make_synthetic.py"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from emgpro.synthetic import write_subject  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/synthetic")
ap.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
a = ap.parse_args()
for s in a.subjects:
    write_subject(a.out, s)
    print("wrote subject", s)
