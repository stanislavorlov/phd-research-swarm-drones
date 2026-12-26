"""
student_outage.py -- return and outage of offline students on a given seed set   (audit P1, numeric item 9)

Paper 1 Table 7 is on the development set (800000-800255), but its "x the student's outage" column divides by the
students' TEST-set outage (0.0447, from online_test.json). This prints the development-set outage of the same
students, so the column can be recomputed on one set.

    python3 student_outage.py --names A7 --seeds 0 1 2 --seed0 800000 --n 256
    python3 student_outage.py --names A7 C_b1 --seeds 0 1 2 --seed0 800000 --n 64     # Table 8's 64-scenario subset

CPU, a few minutes. Writes results2/final/student_outage_<seed0>_<n>.json.
NOTE: written without being executed by its author.
"""
import argparse, json, os
import numpy as np
from bc2 import load_student
from models import NetPolicy
from evalproto import returns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["A7"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seed0", type=int, default=800_000)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--root", default="results2")
    a = ap.parse_args()
    sc = list(range(a.seed0, a.seed0 + a.n)); out = {}
    for name in a.names:
        R, O = [], []
        for s in a.seeds:
            actor, cfg = load_student(os.path.join(a.root, name, f"seed{s}", "best.pt"))
            r, o = returns(NetPolicy(actor.cpu().eval()), sc, cfg)
            R.append(float(r.mean())); O.append(float(o.mean()))
            print(f"{name} seed{s}: return {R[-1]:.2f}  outage {O[-1]:.4f}")
        out[name] = dict(seeds=a.seeds, returns=R, outage=O, mean_return=float(np.mean(R)), mean_outage=float(np.mean(O)))
        print(f"{name}: mean return {np.mean(R):.2f}  mean outage {np.mean(O):.4f}\n")
    json.dump(dict(seed0=a.seed0, n=a.n, results=out), open(os.path.join(a.root, "final", f"student_outage_{a.seed0}_{a.n}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
