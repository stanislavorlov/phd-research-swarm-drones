"""
j_noise.py -- how noisy are the planner-referenced values Q = r + J(s')?   (audit P2, S3)

The paired dataset scores both branches with ONE run of the strong planner per step (solver_advantages.py,
rng_seed = t). The planner uses random restarts and has not converged (Table 1), so J carries search noise
that was never measured. This script re-solves J from the SAME next states with independent restart seeds
and reports how much the branch gap Q_A - Q_B moves.

    python3 j_noise.py --smoke                       # 4 scenarios x 2 repeats, checks that it runs
    python3 j_noise.py --n 60 --reps 4               # the real run: 60 of the 300 scenarios, 4 independent repeats

Outputs (printed, and saved to --out as .npz):
  * per-state s.d. of the gap across repeats, and its ratio to the s.d. of the gap across states (1.933)
  * intraclass correlation of the gap across repeats (1 = no search noise)
  * mean gap per repeat (compare with +0.857)
  * fraction of states where the weak branch is better, per repeat, and the fraction where the SIGN of the gap
    is the same in every repeat (the stable share of the 20.6% "weak is better" states)
  * the same numbers for the original rng_seed = t run if --adv data/adv_train.pt is given (rep 0)

Same planner, same next states, same users; only rng_seed changes (rep r uses rng_seed = t + 1000 * r).
Cost: one batched planner call per step per repeat, i.e. reps x 20 calls on 2 x n scenarios.

NOTE: written without being executed by its author. Run --smoke first.
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch

from commenv import EnvConfig, CommEnv
from planner_state import plan_from_state


@torch.no_grad()
def gaps_for(p, k, reps, kw, rng_offset=1000, smoke=False):
    seeds = list(p["seeds"])[:k]
    aA, cA = torch.as_tensor(p["actions_a"][:k]).float(), torch.as_tensor(p["channels_a"][:k]).long()
    aB, cB = torch.as_tensor(p["actions_b"][:k]).float(), torch.as_tensor(p["channels_b"][:k]).long()
    cfg = EnvConfig(**p["cfg"]) if isinstance(p.get("cfg"), dict) else EnvConfig()
    env = CommEnv(cfg, seeds); env.reset()
    S, T = env.B, cfg.T
    T_use = min(T, 3) if smoke else T
    gap = np.zeros((reps, S, T_use)); imm = np.zeros((S, T_use))
    t0 = time.time()
    for t in range(T_use):
        st = (env.uav.clone(), env.ch.clone(), env.t, env.prev.clone())
        nxt, rew = [], []
        for A_, C_ in ((aA, cA), (aB, cB)):
            env.uav, env.ch, env.t, env.prev = st[0].clone(), st[1].clone(), st[2], st[3].clone()
            _, r, _, _ = env.step(A_[:, t], C_[:, t])
            nxt.append((env.uav.clone(), env.ch.clone())); rew.append(r.float())
        imm[:, t] = (rew[0] - rew[1]).numpy()
        h = T - t - 1
        for rep in range(reps):
            if h > 0:
                users = env.users_traj[:, t + 2:T + 1]
                sol = plan_from_state(torch.cat([users, users], 0),
                                      torch.cat([nxt[0][0], nxt[1][0]], 0),
                                      torch.cat([nxt[0][1], nxt[1][1]], 0),
                                      cfg, rng_seed=t + rng_offset * rep, **kw)
                J = torch.as_tensor(sol["J"]).float(); Ja, Jb = J[:S], J[S:]
            else:
                Ja = Jb = torch.zeros(S)
            gap[rep, :, t] = (rew[0] + Ja - rew[1] - Jb).numpy()
        env.uav, env.ch, env.t, env.prev = st[0].clone(), st[1].clone(), st[2], st[3].clone()
        env.step(aA[:, t], cA[:, t])
        print(f"  step {t+1:2d}/{T_use}  h={h:2d}  gaps per rep {np.round(gap[:, :, t].mean(1), 3)}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    return gap, imm


def report(gap, label):
    R = gap.shape[0]
    g = gap.reshape(R, -1)                                  # [reps, states]
    between = g.mean(0).var(ddof=1)                         # variance of the state means
    within = g.var(0, ddof=1).mean() if R > 1 else float("nan")
    icc = (between - within / R) / (between - within / R + within) if R > 1 else float("nan")
    sign_stable = np.mean(np.all(g > 0, 0) | np.all(g < 0, 0)) if R > 1 else float("nan")
    weak_better_all = np.mean(np.all(g < 0, 0)) if R > 1 else float("nan")
    print(f"\n== {label}: {g.shape[1]} states x {R} repeats")
    print(f"  mean gap per repeat           {np.round(g.mean(1), 3)}   (paper: +0.857 on all 6,000 states)")
    print(f"  sd of gap across states        {g.std(1, ddof=1).round(3)}   (paper: 1.933)")
    print(f"  per-state sd across repeats    {np.sqrt(within):.3f}   ratio to across-state sd {np.sqrt(within)/g.std(1, ddof=1).mean():.3f}")
    print(f"  ICC of the gap across repeats  {icc:.3f}")
    print(f"  weak better, per repeat        {np.round((g < 0).mean(1), 3)}   (paper: 0.206)")
    print(f"  sign identical in all repeats  {sign_stable:.3f}")
    print(f"  weak better in EVERY repeat    {weak_better_all:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs_train.pt")
    ap.add_argument("--n", type=int, default=60, help="scenarios (the first n of the pairs file)")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results2/final/j_noise.npz")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.reps, a.restarts, a.rounds, a.iters = 4, 2, 1, 1, 5
    p = torch.load(a.pairs, map_location="cpu", weights_only=False)
    kw = dict(restarts=a.restarts, rounds=a.rounds, adam_iters=a.iters, device=a.device)
    print(f"{a.n} scenarios, {a.reps} independent restart seeds, planner {a.restarts}x{a.rounds}x{a.iters}")
    gap, imm = gaps_for(p, a.n, a.reps, kw, smoke=a.smoke)
    report(gap, "branch gap Q_A - Q_B")
    print(f"  immediate part (no search noise): {imm.mean():+.3f}")
    if not a.smoke:
        import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
        np.savez(a.out, gap=gap, imm=imm, n=a.n, reps=a.reps, planner=np.array([a.restarts, a.rounds, a.iters]))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
