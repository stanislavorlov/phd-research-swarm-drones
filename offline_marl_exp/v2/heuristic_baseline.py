"""
heuristic_baseline.py -- simple decentralized heuristics in the papers' units   (audit P1, S7)

Two policies, both deterministic, evaluated exactly like a student (evalproto.returns on the same seeds):

  lloyd_sense : CENTRALIZED placement, DECENTRALIZED channels. At t = 0, Lloyd centers of the current users are
                matched to UAVs (Hungarian); each UAV then moves toward its center (re-computed every step from the
                current users) at up to vmax. Each UAV picks the channel with the lowest co-channel power it senses
                at its own position, from the OTHER UAVs' channels at the previous step (the one-step-delayed rule
                of paper 1, Sec. 4.2), and switches only if that lowers the sensed power by more than --hyst.
  local_sense : FULLY LOCAL. Each UAV moves toward the centroid of the users within radius k (stays if none) and
                uses the same sensed-power channel rule.

Both see what a deployed UAV could plausibly see (local users, sensed power) except lloyd_sense's placement, which
uses all user positions; report it as an upper reference for placement.

    python3 heuristic_baseline.py --smoke
    python3 heuristic_baseline.py --seed0 900000 --n 1024 --planner strong++     # frozen test set, paper 1 units

Prints return, normalized score (ratio of means, the papers' convention) and outage, next to stay-put.

NOTE: written without being executed by its author. Run --smoke first.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from commenv import EnvConfig, StayPut
from evalproto import returns


def lloyd(users, n, iters=8):
    cen = [users[0]]
    for _ in range(n - 1):
        d = np.min([((users - c) ** 2).sum(1) for c in cen], 0)
        cen.append(users[d.argmax()])
    cen = np.array(cen, float)
    for _ in range(iters):
        a = ((users[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        for m in range(n):
            if (a == m).any():
                cen[m] = users[a == m].mean(0)
    return cen


class SensePolicy:
    def __init__(self, mode="lloyd_sense", k=6.0, hyst=0.10):
        self.mode, self.k, self.hyst = mode, k, hyst
        self.name = mode

    def _sensed(self, uav, ch, cfg):
        # uav [N,2], ch [N] -> sensed co-channel power per (UAV, channel), excluding the UAV itself
        d2 = ((uav[:, None] - uav[None]) ** 2).sum(-1)
        g = (d2 + cfg.H ** 2) ** (-cfg.alpha / 2.0)
        np.fill_diagonal(g, 0.0)
        C = cfg.n_channels
        onehot = np.eye(C)[ch]                       # [N,C]
        return g @ onehot                            # [N,C]

    def act(self, env, obs):
        cfg = env.cfg; B, N = env.B, cfg.n_agents
        uav = env.uav.cpu().numpy(); ch = env.ch.cpu().numpy()
        t = min(int(env.t), env.users_traj.shape[1] - 1)
        users = env.users_traj[:, t].cpu().numpy()   # [B,U,2] current user positions
        disp = np.zeros((B, N, 2)); ch_new = ch.copy()
        for b in range(B):
            if self.mode == "lloyd_sense":
                cen = lloyd(users[b], N)
                cost = ((uav[b][:, None] - cen[None]) ** 2).sum(-1)
                r, c = linear_sum_assignment(cost)
                target = cen[c[np.argsort(r)]]
            else:
                target = uav[b].copy()
                for i in range(N):
                    near = ((users[b] - uav[b][i]) ** 2).sum(1) <= self.k ** 2
                    if near.any():
                        target[i] = users[b][near].mean(0)
            step = (target - uav[b]) / cfg.vmax
            nrm = np.linalg.norm(step, axis=1, keepdims=True)
            disp[b] = step / np.maximum(1.0, nrm)
            P = self._sensed(uav[b], ch[b], cfg)      # previous-step channels of the others
            for i in range(N):
                best = int(P[i].argmin())
                if P[i, best] < (1.0 - self.hyst) * P[i, ch[b][i]]:
                    ch_new[b][i] = best
        return torch.as_tensor(disp, dtype=torch.float32), torch.as_tensor(ch_new, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=800_000)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=float, default=6.0)
    ap.add_argument("--hyst", type=float, default=0.10)
    ap.add_argument("--planner", default="strong++", help="reference budget, for the normalized score")
    ap.add_argument("--refs", default=None, help="refs npz from final_eval.py (stay, expert); default: results2/final/refs_<seed0>_<n>_<planner>.npz")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n = 4
    cfg = EnvConfig()
    seeds = list(range(a.seed0, a.seed0 + a.n))
    rs, os_ = returns(StayPut(), seeds, cfg)
    out = {"stay_put": (float(rs.mean()), float(os_.mean()))}
    for mode in ("lloyd_sense", "local_sense"):
        r, o = returns(SensePolicy(mode, a.k, a.hyst), seeds, cfg)
        out[mode] = (float(r.mean()), float(o.mean()))
    ref = a.refs or f"results2/final/refs_{a.seed0}_{a.n}_{a.planner}.npz"
    planner = None
    if os.path.exists(ref):
        z = np.load(ref); planner = float(np.mean(z[[k for k in z.files if "exp" in k][0]]))
    print(f"\n{len(seeds)} scenarios from seed {a.seed0}; reference file {'found' if planner else 'NOT found (no normalized score)'}")
    for k_, (r, o) in out.items():
        ns = f"{(r - out['stay_put'][0]) / (planner - out['stay_put'][0]):.3f}" if planner else "  -  "
        print(f"  {k_:12s} return {r:8.2f}   normalized {ns}   outage {o:.4f}")
    if not a.smoke:
        os.makedirs("results2/final", exist_ok=True)
        json.dump(dict(seed0=a.seed0, n=a.n, k=a.k, hyst=a.hyst, results=out, planner=planner),
                  open(f"results2/final/heuristic_{a.seed0}_{a.n}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
