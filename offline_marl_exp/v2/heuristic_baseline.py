"""
heuristic_baseline.py (v2) -- simple heuristics in the papers' units   (audit P1, S7)

v1 scored below stay-put (32.1 and 19.4 against 50.6) because of three design flaws, fixed here:
  1. channels: every UAV switched at the same step on the others' stale channels, so they could pile onto one
     channel. Now ASYNCHRONOUS: at step t only UAV (t mod N) may switch, and it sees the others' CURRENT channels.
  2. lloyd placement: Lloyd was re-solved from a fresh farthest-point init every step, so targets jumped and UAVs
     oscillated. Now each UAV's center is warm-started from its own position (one center per UAV, no matching).
  3. local placement: UAVs chased the same centroid and bunched. Now each UAV moves to the centroid of the users
     for which it is the NEAREST of the UAVs it can see (a local Voronoi cell within radius k).

Policies (deterministic, evaluated exactly like a student, evalproto.returns on the same seeds):
  stay_sense   no movement, asynchronous sensed-power channel rule    -- isolates the channel rule
  lloyd_keep   Lloyd tracking (all users), initial channels kept        -- isolates placement
  lloyd_sense  Lloyd tracking (all users) + channel rule               -- centralized placement, local channels
  local_sense  local Voronoi within k + channel rule                    -- fully local
Channel rule: switch to the channel with the lowest co-channel power sensed at the UAV's position, only if it is
lower than the current channel's by more than --hyst (relative).

    python3 heuristic_baseline.py --smoke
    python3 heuristic_baseline.py --seed0 900000 --n 1024 --planner strong++

NOTE: written without being executed by its author. Run --smoke first.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import torch

from commenv import EnvConfig, StayPut
from evalproto import returns


def gain(a, b, cfg):
    d2 = ((a[:, None] - b[None]) ** 2).sum(-1)
    return (d2 + cfg.H ** 2) ** (-cfg.alpha / 2.0)


class Heuristic:
    def __init__(self, move="lloyd", chan=True, k=6.0, hyst=0.10, lloyd_iters=3):
        self.move, self.chan, self.k, self.hyst, self.iters = move, chan, k, hyst, lloyd_iters
        self.name = f"{move}_{'sense' if chan else 'keep'}"

    def _targets(self, uav, users, cfg):
        N = len(uav)
        if self.move == "stay":
            return uav.copy()
        if self.move == "lloyd":                       # warm-started Lloyd: center i stays tied to UAV i
            cen = uav.copy()
            for _ in range(self.iters):
                a = ((users[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
                for m in range(N):
                    if (a == m).any():
                        cen[m] = users[a == m].mean(0)
            return cen
        # local Voronoi: users within k of UAV i for which i is the nearest among the UAVs i can see
        tgt = uav.copy()
        dU = np.sqrt(((users[:, None] - uav[None]) ** 2).sum(-1))          # [U,N]
        dP = np.sqrt(((uav[:, None] - uav[None]) ** 2).sum(-1))            # [N,N]
        for i in range(N):
            vis = np.flatnonzero(dP[i] <= self.k)                          # includes i itself
            mine = (dU[:, i] <= self.k) & (dU[:, vis].argmin(1) == np.flatnonzero(vis == i)[0])
            if mine.any():
                tgt[i] = users[mine].mean(0)
        return tgt

    def act(self, env, obs):
        cfg = env.cfg; B, N = env.B, cfg.n_agents
        uav = env.uav.cpu().numpy(); ch = env.ch.cpu().numpy().copy()
        t = min(int(env.t), env.users_traj.shape[1] - 1)
        users = env.users_traj[:, t].cpu().numpy()
        disp = np.zeros((B, N, 2))
        who = int(env.t) % N                                               # asynchronous: one UAV per step
        for b in range(B):
            tgt = self._targets(uav[b], users[b], cfg)
            step = (tgt - uav[b]) / cfg.vmax
            disp[b] = step / np.maximum(1.0, np.linalg.norm(step, axis=1, keepdims=True))
            if self.chan:
                g = gain(uav[b], uav[b], cfg); np.fill_diagonal(g, 0.0)
                P = g[who] @ np.eye(cfg.n_channels)[ch[b]]                 # power at UAV `who`, per channel
                best = int(P.argmin())
                if P[best] < (1.0 - self.hyst) * P[ch[b][who]]:
                    ch[b][who] = best
        return torch.as_tensor(disp, dtype=torch.float32), torch.as_tensor(ch, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=800_000)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=float, default=6.0)
    ap.add_argument("--hyst", type=float, default=0.10)
    ap.add_argument("--planner", default="strong++")
    ap.add_argument("--refs", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n = 4
    cfg = EnvConfig()
    seeds = list(range(a.seed0, a.seed0 + a.n))
    pols = [Heuristic("stay", True, a.k, a.hyst), Heuristic("lloyd", False, a.k, a.hyst),
            Heuristic("lloyd", True, a.k, a.hyst), Heuristic("local", True, a.k, a.hyst)]
    rs, os_ = returns(StayPut(), seeds, cfg)
    out = {"stay_put": dict(returns=rs.tolist(), mean=float(rs.mean()), outage=float(os_.mean()))}
    for p in pols:
        r, o = returns(p, seeds, cfg)
        out[p.name] = dict(returns=r.tolist(), mean=float(r.mean()), outage=float(o.mean()))
    ref = a.refs or f"results2/final/refs_{a.seed0}_{a.n}_{a.planner}.npz"
    planner = float(np.mean(np.load(ref)["expert"])) if os.path.exists(ref) else None
    s = out["stay_put"]["mean"]
    print(f"\n{len(seeds)} scenarios from seed {a.seed0}; reference {'found' if planner else 'NOT found'}")
    for k_, v in out.items():
        ns = f"{(v['mean'] - s) / (planner - s):.3f}" if planner else "  -  "
        print(f"  {k_:12s} return {v['mean']:8.2f}   normalized {ns}   outage {v['outage']:.4f}")
    if not a.smoke:
        json.dump(dict(version=2, seed0=a.seed0, n=a.n, k=a.k, hyst=a.hyst, planner=planner,
                       results={k_: {kk: vv for kk, vv in v.items() if kk != "returns"} for k_, v in out.items()},
                       per_scenario={k_: v["returns"] for k_, v in out.items()}),
                  open(f"results2/final/heuristic_v2_{a.seed0}_{a.n}.json", "w"))


if __name__ == "__main__":
    main()