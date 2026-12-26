"""
make_p2_figs_v19.py -- make_p2_figs.py with the audit's figure fixes (paper 2 v19): "≈ 0" instead of signed zeros,
planner-referenced labels, US spelling, seed-range bands on the online curves, "monitor set" on the BC + DAgger line,
distinct markers per advantage source and the clamp note moved to the lower right. Same arguments and outputs.
NOTE: written without being executed by its author.
make_p2_figs.py -- Figures 2-5 of paper 2 from files already on disk. numpy + matplotlib only; no torch.

    python3 make_p2_figs.py                         # all figures it has data for, into figs/
    python3 make_p2_figs.py --only 3 4              # just some
    python3 make_p2_figs.py --root results2 --adv data/learned_adv_L125_s0.npz

Fig 2 needs data/learned_adv_*.npz from dump_learned_adv.py (one critic re-train). Figs 3-5 read only
results2/: final_eval_*_strong++.json, M_mix/seed*/log.txt, online/ft_*/run_masked_seed*.npz,
<arm>/seed*/{summary.json,log.txt}. Every number drawn is also printed, so the captions can be checked.
"""
from __future__ import annotations
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# palette shared with fig1 (paired-counterfactual schematic)
BLUE, ORANGE, AQUA, PURPLE, INK, INK2, MUTED, GRID = ("#2a78d6", "#eb6834", "#1baf7a", "#7b5cd6",
                                                      "#0b0b0b", "#52514e", "#9a9892", "#dcdbd6")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "legend.frameon": False})
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), T95.get(len(x), 1.96) * float(x.std(ddof=1)) / np.sqrt(len(x))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=400, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}/{name}.png/.pdf")


# ----------------------------------------------------------------------------- Fig 2
def _g(v, d=3):
    """Print a value that rounds to zero as '≈ 0' instead of a signed zero."""
    return "≈ 0" if abs(v) < 0.5 * 10 ** (-d) else f"{v:+.{d}f}"


def fig2(a):
    f = a.adv or (sorted(glob.glob("data/learned_adv_*.npz")) or [None])[0]
    if not f or not os.path.exists(f):
        print("Fig 2: no learned_adv npz -- run dump_learned_adv.py first; skipped"); return
    d = np.load(f)
    S, T, N = int(d["S"]), int(d["T"]), int(d["N"])
    eA, eB = d["exact_adv_a"], d["exact_adv_b"]                       # [S, T], per state
    L = d["learned_adv"].reshape(T, 2, S, N).mean(-1)                 # pair_rows order: (t, branch, s, agent)
    lA, lB = L[:, 0].T, L[:, 1].T                                     # [S, T]
    eg, lg = (eA - eB).ravel(), (lA - lB).ravel()
    print(f"Fig 2 ({os.path.basename(f)}): exact gap {eg.mean():+.3f} (sd {eg.std():.3f}, weak better at "
          f"{100 * (eg < 0).mean():.1f}%)   learned gap {lg.mean():+.4f} (sd {lg.std():.4f})   "
          f"corr {np.corrcoef(eg, lg)[0, 1]:+.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.42))
    for k, (A, B, ttl) in enumerate(((eA, eB, "(a) planner-referenced"), (lA, lB, "(b) learned IQL critic"))):
        lo, hi = np.percentile(np.r_[A.ravel(), B.ravel()], [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for X, c, lab in ((A, BLUE, "branch A (strong)"), (B, ORANGE, "branch B (weak)")):
            ax[k].hist(X.ravel(), bins=bins, color=c, alpha=0.45, lw=0, label=lab)
            ax[k].axvline(X.mean(), color=c, lw=1.2)
        g = A.mean() - B.mean()
        ytop = ax[k].get_ylim()[1] * 1.22
        ax[k].set_ylim(0, ytop)
        ax[k].annotate("", xy=(A.mean(), 0.86 * ytop), xytext=(B.mean(), 0.86 * ytop),
                       arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
        ax[k].text((A.mean() + B.mean()) / 2, 0.895 * ytop, f"gap {_g(g)}", ha="center", va="bottom", fontsize=8,
                       bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        ax[k].set_title(ttl, fontsize=8.5, loc="left"); ax[k].set_xlabel("advantage, per state"); ax[k].set_yticks([])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.36, -0.2))
    m = np.percentile(np.abs(eg), 99.5)
    ax[2].scatter(eg, lg, s=2, color=INK2, alpha=0.25, lw=0)
    ax[2].axhline(0, color=GRID, lw=0.8, zorder=0); ax[2].axvline(0, color=GRID, lw=0.8, zorder=0)
    ax[2].plot([-m, m], [-m, m], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax[2].set_xlim(-m, m); ax[2].set_ylim(-m, m)
    ax[2].set_xlabel(r"planner-referenced $Q_A - Q_B$"); ax[2].set_ylabel(r"learned $Q_A - Q_B$")
    ax[2].set_title("(c) branch gap, state by state", fontsize=8.5, loc="left")
    ax[2].text(0.03, 0.95, "r " + ("≈ 0" if abs(np.corrcoef(eg, lg)[0, 1]) < 0.005 else f"= {np.corrcoef(eg, lg)[0, 1]:+.2f}"), transform=ax[2].transAxes, va="top", fontsize=8)
    save(fig, a.out, "fig_advantages")


# ----------------------------------------------------------------------------- Fig 3
OFFLINE = [  # (label, file tag, key)  -- order is cosmetic; the plot sorts by mean
    ("hard selection (planner advantage)", "offline5_test", "P_hard"),
    ("BC, strong labels (clean data)", "quality_test", "Q_strong"),
    (r"exact AWR, $\beta$=0.5", "offline5_test", "P05_pairs"),
    ("BC, mixed data", "offline5_test", "B_mix"),
    ("random selection (control)", "offline5_test", "P_rand"),
    ("BC, paired data (unweighted)", "offline5_test", "P0_pairs"),
    (r"IQL, learned advantage, $\beta$=1.25", "offline5_test", "L125_pairs"),
    ("MADT, mixed data", None, "M_mix"),
]
FINAL = re.compile(r"\[final\].*return\s+([\d.]+)\s+norm\s+([\d.]+).*\(stay\s+([\d.]+),\s+den\s+([\d.]+)\)")


def load_final(root, tag):
    p = os.path.join(root, "final", f"final_eval_{tag}_strong++.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fig3(a):
    rows, stay, den = [], None, None
    for lab, tag, key in OFFLINE:
        if tag is None:                                                 # MADT: last [final] line of each log
            r = []
            for lg in sorted(glob.glob(os.path.join(a.root, key, "seed*", "log.txt"))):
                hits = [FINAL.search(l) for l in open(lg, errors="replace")]
                hits = [h for h in hits if h]
                if hits:
                    r.append(float(hits[-1].group(1)))
                    st_, dn_ = float(hits[-1].group(3)), float(hits[-1].group(4))
            if not r:
                print(f"Fig 3: no [final] lines for {key}; skipped"); continue
            ret = np.array(r)
        else:
            d = load_final(a.root, tag)
            if d is None or key not in d["results"]:
                print(f"Fig 3: {key} not in final_eval_{tag}; skipped"); continue
            ret = np.array(d["results"][key]["returns"], float)
            st_, dn_ = d["stay"], d["expert"] - d["stay"]
        if stay is None:
            stay, den = st_, dn_
        elif abs(st_ - stay) > 0.05 or abs(dn_ - den) > 0.05:
            raise SystemExit(f"{key}: reference stay/den {st_:.2f}/{dn_:.2f} differs from {stay:.2f}/{den:.2f}")
        norm = (ret - stay) / den                                       # per-student ratio of means
        rows.append((lab, key, ret, norm))
    qd = load_final(a.root, "quality_test")
    qd_norm = None
    if qd and "QD_strong" in qd["results"]:
        qd_norm = (np.mean(qd["results"]["QD_strong"]["returns"]) - stay) / den
    if not rows:
        print("Fig 3: no offline results found under", os.path.abspath(a.root), "; skipped"); return
    rows.sort(key=lambda r: r[3].mean())
    print(f"Fig 3 (test, n=1024 scenarios, stay {stay:.2f}, den {den:.2f}; interval = t 95% CI over students):")
    for lab, key, ret, norm in rows[::-1]:
        m, h = tci(norm); mr, hr = tci(ret)
        print(f"  {key:<11} n={len(ret)}  return {mr:6.2f} +/- {hr:4.2f}   norm {m:.3f} +/- {h:.3f}")
    if qd_norm is not None:
        print(f"  {'QD_strong':<11} norm {qd_norm:.3f}  (reference line)")
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(rows) + 0.8))
    for y, (lab, key, ret, norm) in enumerate(rows):
        m, h = tci(norm)
        c = BLUE if key in ("P_hard", "P05_pairs") else (PURPLE if key in ("L125_pairs", "M_mix") else INK2)
        jit = (np.arange(len(norm)) - (len(norm) - 1) / 2) * 0.06
        ax.scatter(norm, y + jit, s=9, color=c, alpha=0.45, lw=0, zorder=3)
        ax.errorbar(m, y, xerr=h, fmt="o", ms=4.5, color=c, ecolor=c, elinewidth=1.4, capsize=2.5, zorder=4)
        ax.text(max(m + h, norm.max()) + 0.008, y, f"{m:.3f}", va="center", fontsize=7.5, color=c)   # clear of the points
    if qd_norm is not None:
        ax.axvline(qd_norm, color=AQUA, lw=1.1, ls=(0, (4, 2)))
        ax.text(qd_norm - 0.006, len(rows) - 0.55, f"DAgger, strong\nlabels ({qd_norm:.3f})",
                color=AQUA, fontsize=7.5, ha="right", va="top")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("normalized test return  (stay-put = 0, reference planner = 1)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, a.out, "fig_offline_test")


# ----------------------------------------------------------------------------- Fig 4
def fig4(a):
    arms = [("ft_hard", "hard-selection start + online", BLUE), ("ft_bc", "BC start + online", AQUA),
            ("ft_scratch", "from scratch", ORANGE)]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    print("Fig 4 (monitor, 128 scenarios; mean over scenarios at each evaluation):")
    any_ = False
    for arm, lab, c in arms:
        fs = sorted(glob.glob(os.path.join(a.root, "online", arm, "run_masked_seed*.npz")))
        if not fs:
            print(f"  {arm}: no npz; skipped"); continue
        curves = []
        for f in fs:
            d = np.load(f)
            it, y = d["iters"], d["returns"].mean(1)
            curves.append((it, y))
            ax.plot(it, y, color=c, lw=0.7, alpha=0.45)
        it0 = curves[0][0]
        if all(len(i) == len(it0) and np.all(i == it0) for i, _ in curves):
            Y = np.stack([y for _, y in curves])
            ax.fill_between(it0, Y.min(0), Y.max(0), color=c, alpha=0.12, lw=0)   # range over seeds
            ax.plot(it0, Y.mean(0), color=c, lw=2.0, label=f"{lab}, {len(fs)} seeds")
            print(f"  {arm:<10} it {int(it0[0])}: {Y[:, 0].mean():6.2f}   it {int(it0[-1])}: {Y[:, -1].mean():6.2f}  "
                  f"(per seed {np.round(Y[:, -1], 2)})")
        any_ = True
    if not any_:
        plt.close(fig); return
    for arm, lab, c in (("online_A7", "paper 1 setting (bcast = 0): distilled start", BLUE),
                        ("scratch_450", "paper 1 setting (bcast = 0): from scratch", ORANGE)):   # same protocol, poorer observation
        fs = sorted(glob.glob(os.path.join(a.root, "online", arm, "run_masked_seed*.npz")))
        if not fs:
            continue
        Y = np.stack([np.load(f)["returns"].mean(1) for f in fs]); it = np.load(fs[0])["iters"]
        ax.plot(it, Y.mean(0), color=c, lw=1.3, ls=(0, (3, 2)), alpha=0.9, label=f"{lab}, {len(fs)} seeds")
        print(f"  {arm:<10} it {int(it[-1])}: {Y[:, -1].mean():6.2f}   last-5 mean {Y[:, -5:].mean():6.2f}  (paper 1 configuration)")
    ax.axvspan(0, a.warmup, color=GRID, alpha=0.45, lw=0)
    ax.text(a.warmup / 2, 0.50, "critic warm-up\n(actor frozen)", transform=ax.get_xaxis_transform(),
            ha="center", va="center", fontsize=7.5, color=INK2)
    qd = [json.load(open(p))["monitor_return_best"] for p in sorted(glob.glob(os.path.join(a.root, "QD_strong", "seed*", "summary.json")))]
    if qd:
        ax.axhline(np.mean(qd), color=INK2, lw=0.9, ls=(0, (4, 2)))
        ax.text(ax.get_xlim()[1], np.mean(qd) + 1.0, f"BC + DAgger, strong labels (monitor set, {np.mean(qd):.2f})",
                ha="right", va="bottom", fontsize=7.5, color=INK2)
        print(f"  QD_strong monitor reference {np.mean(qd):.2f} over {len(qd)} students")
    ax.set_xlabel("PPO iteration  (640 team steps each)"); ax.set_ylabel("monitor return")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, a.out, "fig_online_curves")
    fig4_long(a)


def fig4_long(a):
    """Fig 2b: the 4,500-iteration reruns (bcast = 6). Mean of three seeds, thin lines are seeds."""
    root = a.longroot or a.root
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    print("Fig 2b (4,500-iteration reruns, monitor):")
    for arm, lab, c in (("ft_hard_4500", "hard-selection start + online", BLUE), ("ft_scratch_4500", "from scratch", ORANGE)):
        fs = sorted(glob.glob(os.path.join(root, "online", arm, "run_masked_seed*.npz")))
        if not fs:
            plt.close(fig); print(f"  {arm}: no npz; skipped"); return
        D = [np.load(f) for f in fs]
        it = D[0]["iters"]; Y = np.stack([d["returns"].mean(1) for d in D])
        for y in Y:
            ax.plot(it, y, color=c, lw=0.6, alpha=0.4)
        ax.fill_between(it, Y.min(0), Y.max(0), color=c, alpha=0.12, lw=0)   # range over seeds
        ax.plot(it, Y.mean(0), color=c, lw=2.0, label=f"{lab}, {len(fs)} seeds")
        print(f"  {arm:<16} last-10-eval mean {Y[:, -10:].mean():6.2f}  per seed {np.round(Y[:, -10:].mean(1), 2)}")
    ax.axvline(450, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(470, ax.get_ylim()[0] + 2, "450", fontsize=7.5, color=INK2)
    qd = [json.load(open(p))["monitor_return_best"] for p in sorted(glob.glob(os.path.join(a.root, "QD_strong", "seed*", "summary.json")))]
    if qd:
        ax.axhline(np.mean(qd), color=INK2, lw=0.9, ls=(0, (4, 2)))
        ax.text(4500, np.mean(qd) + 0.8, f"BC + DAgger, strong labels (monitor set, {np.mean(qd):.2f})", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("PPO iteration  (640 team steps each)"); ax.set_ylabel("monitor return")
    ax.legend(fontsize=7, loc="lower right"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, a.out, "fig_online_long")


# ----------------------------------------------------------------------------- Fig 5
NEFF = re.compile(r"weights\[(\w+)\].*?p99\s+([\d.]+)\s+max\s+([\d.]+)\s+n_eff\s+(\d+)/(\d+)")
OLD = re.compile(r"AWR weights:.*n_eff\s+(\d+)/(\d+)")
FIG5 = [  # (arm, label, source)
    ("P0_pairs", r"$\beta$=0 (BC)", "solver"), ("P05_pairs", r"$\beta$=0.5", "solver"),
    ("P1_pairs", r"$\beta$=1", "solver"), ("P3_pairs", r"$\beta$=3", "solver"),
    ("P_hard", "hard", "solver"), ("P_rand", "rand", "solver"),
    ("L05_pairs", r"$\beta$=0.5", "learned"), ("L075_pairs", r"$\beta$=0.75", "learned"),
    ("L125_pairs", r"$\beta$=1.25", "learned"),
]


def read_arm(root, arm, source):
    """Per-seed (monitor return, n_eff fraction, p99, max). A seed counts only if its log carries a header written
    by the current iql.py with the matching weight source -- this drops leftovers from earlier code (the stale
    P1_pairs seeds 1-4). beta = 0 is exempt: every version reduces it to unweighted BC."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, arm, "seed*"))):
        sj, lg = os.path.join(d, "summary.json"), os.path.join(d, "log.txt")
        if not (os.path.exists(sj) and os.path.exists(lg)):
            continue
        txt = open(lg, errors="replace").read()
        ok = f"weights={source}/" in txt or arm == "P0_pairs"
        m = list(NEFF.finditer(txt))
        if m:
            neff, p99, mx = int(m[-1].group(4)) / int(m[-1].group(5)), float(m[-1].group(2)), float(m[-1].group(3))
        else:
            o = list(OLD.finditer(txt))
            if not o:
                ok = False; neff = p99 = mx = float("nan")
            else:
                neff, p99, mx = int(o[-1].group(1)) / int(o[-1].group(2)), float("nan"), float("nan")
        if not ok:
            print(f"  (dropped {d}: no '{source}' header from the current code)"); continue
        out.append((json.load(open(sj))["monitor_return_best"], neff, p99, mx))
    return np.array(out) if out else None


def fig5(a):
    print("Fig 5 (monitor return against n_eff):")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    pts = {}
    for arm, lab, src in FIG5:
        r = read_arm(a.root, arm, src)
        if r is None:
            print(f"  {arm}: nothing usable; skipped"); continue
        pts[arm] = r
        m, h = tci(r[:, 0]); x = 100 * r[:, 1].mean()
        c = PURPLE if src == "learned" else (BLUE if arm != "P_rand" else INK2)
        one = len(r) == 1
        ax.scatter(100 * r[:, 1], r[:, 0], s=8, color=c, alpha=0.35, lw=0, zorder=2)
        mk = "^" if src == "learned" else ("s" if arm == "P_rand" else "o")
        ax.errorbar(x, m, yerr=None if one else h, fmt=mk, ms=5, mfc="white" if one else c, mec=c, color=c,
                    elinewidth=1.2, capsize=2.5, zorder=4)
        dx, dy, ha = {"P_rand": (1.2, -2.4, "left"), "P_hard": (-1.2, 1.6, "right"), "P1_pairs": (1.0, -2.6, "left"),
                      "P05_pairs": (-1.2, 1.4, "right")}.get(arm, (1.2, 1.4, "left"))
        ax.text(x + dx, m + dy, lab + (" (1 seed)" if one else ""), fontsize=7.5, color=c, ha=ha)
        clamp = np.nanmean(np.isclose(r[:, 2], r[:, 3])) if np.isfinite(r[:, 2]).any() else 0
        print(f"  {arm:<11} {src:<7} n={len(r)}  n_eff {x:5.1f}%  return {m:6.2f}" + ("" if one else f" +/- {h:.2f}")
              + ("   p99 == max: w_max clamp active" if clamp > 0.5 and arm not in ("P_hard", "P_rand", "P0_pairs") else ""))
    if not pts:
        plt.close(fig); return
    if "P1_pairs" in pts and "P3_pairs" in pts:                         # the clamp pushes n_eff back UP
        p1, p3 = pts["P1_pairs"], pts["P3_pairs"]
        ax.annotate("", xy=(100 * p3[:, 1].mean(), p3[:, 0].mean()), xytext=(100 * p1[:, 1].mean(), p1[:, 0].mean()),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.0, connectionstyle="arc3,rad=-0.35"))
        ax.text(0.98, 0.03, r"$w_{\max}$ clamp binds at $\beta$=3" "\n" r"(p99 = max), so $n_{\rm eff}$ rises" "\n"
                r"from $\beta$=1 to $\beta$=3", transform=ax.transAxes, fontsize=7.2, color=ORANGE, va="bottom", ha="right")
    if "P0_pairs" in pts:
        ax.axhline(pts["P0_pairs"][:, 0].mean(), color=GRID, lw=0.9, zorder=0)
    ax.scatter([], [], color=BLUE, s=20, marker="o", label="planner-referenced advantages")
    ax.scatter([], [], color=INK2, s=20, marker="s", label="random selection (control)")
    ax.scatter([], [], color=PURPLE, s=20, marker="^", label="learned (IQL) advantages")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_xlabel(r"effective sample size $n_{\rm eff}$ (% of 96,000 rows)"); ax.set_ylabel("monitor return")
    ax.set_xlim(0, 105); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 6, hi + 4)   # room for the clamp note below the bars and the legend above them
    save(fig, a.out, "fig_neff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results2")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--adv", default=None, help="npz from dump_learned_adv.py (default: first data/learned_adv_*.npz)")
    ap.add_argument("--longroot", default="", help="results dir holding online/ft_*_4500")
    ap.add_argument("--warmup", type=int, default=100, help="critic warm-up iterations to shade in Fig 4")
    ap.add_argument("--only", nargs="*", type=int, default=[2, 3, 4, 5])
    a = ap.parse_args()
    if not os.path.isdir(a.root) and not os.path.isabs(a.root):
        # run from anywhere: look for the results folder next to this script, or in its v2/ subfolder
        here = os.path.dirname(os.path.abspath(__file__))
        for base in (here, os.path.join(here, "v2"), os.path.dirname(here)):
            if os.path.isdir(os.path.join(base, a.root)):
                print(f"--root {a.root} not found in {os.getcwd()}; using {base}")
                os.chdir(base); break
        else:
            raise SystemExit(f"--root {a.root} not found; run from the folder that holds it (v2/) or pass --root")
    for k in a.only:
        {2: fig2, 3: fig3, 4: fig4, 5: fig5}[k](a)


if __name__ == "__main__":
    main()