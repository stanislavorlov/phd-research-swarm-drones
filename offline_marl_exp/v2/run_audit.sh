#!/usr/bin/env bash
# run_audit.sh -- the runs that would close the open audit items for paper 1 (v23) and paper 2 (v18).
# Put next to online2.py (the v2 folder) together with j_noise.py, heuristic_baseline.py, make_online2_heads.py.
#
#   bash run_audit.sh smoke        # minutes: checks the three new scripts end to end (numbers meaningless)
#   bash run_audit.sh eval_now     # minutes-hours, EXISTING checkpoints only: radius sweep on the test set + heuristics
#   bash run_audit.sh students     # P1: students 3-4 for the key Table 3/4 rows (DAgger, ~ as costly as the originals)
#   bash run_audit.sh scratch_k    # P1: from-scratch radius sweep, 4,500 it, 3 seeds x 3 radii (long)
#   bash run_audit.sh jnoise       # P2: planner search noise in J (60 scenarios x 4 repeats)
#   bash run_audit.sh ft_more      # P2: fine-tune the weaker offline starts + students 3-4 of the two equal starts
#   bash run_audit.sh heads        # P2: from scratch WITH the MDN/chunk heads (architecture confound)
#   bash run_audit.sh timing       # P1+P2: wall clock of DAgger vs 450 MAPPO iterations on ONE machine
#   bash run_audit.sh status
#
# Everything here was written without being executed by its author. Run `smoke` first and send me any traceback.
# Flags for existing scripts are copied from results2/*/seed0/summary.json, ft.log and run_long.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results2/final
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STU="--d 128 --head mdn --mdn_k 5 --chunk 4 --epochs0 300 --rounds 8 --scen 256 --epochs_round 30 --beta0 0.5 --noise 0.05 --final"
ONL="--arms masked --lr_actor 3e-4 --init_std 0.2 --critic_warmup 100 --final --out results2/online"

case "${1:-help}" in
smoke)
  python3 j_noise.py --smoke
  python3 heuristic_baseline.py --smoke
  python3 make_online2_heads.py
  python3 online2_heads.py --ckpt "results2/P_hard/seed{s}/best.pt" --seeds 0 --iters 30 --scratch --scratch_heads \
      --arms masked --lr_actor 3e-4 --critic_warmup 15 --init_std 0.2 --out results2/online --tag SMOKE_heads
  echo "smoke OK -- remove: rm -r results2/online/SMOKE_heads" ;;

eval_now)
  # P1 S1: the radius sweep already exists (A9_k3, A7 = k6, A9_k10, A9_k15, A8_kinf; 3 DAgger students each) but was
  # only scored on the monitor set. One test-set pass gives the return-vs-radius curve.
  python3 final_eval.py --names A9_k3 A7 A9_k10 A9_k15 A8_kinf --seed0 900000 --n 1024 --planner strong++ --tag radius_test
  # P1 S7: simple decentralized heuristics in the same units (test set, same reference)
  python3 heuristic_baseline.py --seed0 900000 --n 1024 --planner strong++ ;;

students)
  # P1 S3: students 3 and 4 for the rows the conclusions rest on (k = 6, full, all users, all peers, count, sensing, both)
  for s in 3 4; do
    python3 student.py --name A7      --seed $s --k 6    $STU
    python3 student.py --name A8_kinf --seed $s --k 1000 $STU
    python3 student.py --name B_uinf  --seed $s --k 1000 --k_a 6    $STU
    python3 student.py --name B_ainf  --seed $s --k 6    --k_a 1000 $STU
    python3 student.py --name C_b1    --seed $s --k 6    --bcast 1  $STU
    python3 student.py --name D_sense3 --seed $s --k 6   --k_a 6 --bcast 3 $STU
    python3 student.py --name D_sense6 --seed $s --k 6   --k_a 6 --bcast 6 $STU
  done
  python3 final_eval.py --names A7 A8_kinf B_uinf B_ainf C_b1 D_sense3 D_sense6 --seed0 900000 --n 1024 --planner strong++ --tag five_students
  echo "NOTE: final_eval's 'mean' is a mean of per-scenario ratios and its CI is a bootstrap over students;"
  echo "      the papers use a ratio of means with t-based CIs -- send me the per-student 'returns' and I recompute." ;;

scratch_k)
  # P1 S1: is the radius effect also there without imitation, at every radius? (k = 6 and full already exist)
  for k in 3 10 15; do for s in 0 1 2; do
    nohup python3 online2.py --ckpt "results2/A9_k${k}/seed{s}/best.pt" --seeds $s --scratch --iters 4500 $ONL \
        --tag scratch_k${k}_4500 > logs/scratch_k${k}_$s.out 2>&1 &
  done; done
  echo "9 runs started (one core each). Then evaluate with online_test_eval.py, e.g.:"
  echo "  python3 online_test_eval.py --tags scratch_k3_4500 scratch_k10_4500 scratch_k15_4500 --seed0 900000 --n 1024 --planner strong++ \\"
  echo "    --ckpt_map 'scratch_k3_4500=results2/A9_k3/seed{s}/best.pt,scratch' 'scratch_k10_4500=results2/A9_k10/seed{s}/best.pt,scratch' \\"
  echo "               'scratch_k15_4500=results2/A9_k15/seed{s}/best.pt,scratch' --start_names A9_k3 A9_k10 A9_k15 --out results2/final/scratch_k_test.json" ;;

jnoise)
  # P2 S3: re-solve J from the same next states with independent restart seeds
  python3 j_noise.py --pairs data/pairs_train.pt --n 60 --reps 4 --out results2/final/j_noise.npz | tee logs/j_noise.out ;;

ft_more)
  # P2 S1: fine-tune the offline starts that were never fine-tuned (450 it, 3 seeds, same protocol as ft_hard/ft_bc).
  # MADT cannot be fine-tuned with this MAPPO (different architecture) -- not included.
  for name in L125_pairs P0_pairs P05_pairs P_rand; do
    nohup python3 online2.py --ckpt "results2/${name}/seed{s}/best.pt" --seeds 0 1 2 --iters 450 $ONL \
        --tag ft_${name} > logs/ft_${name}.out 2>&1 &
  done
  # P2 S1 power: students 3 and 4 of the two equal-quality starts (adds two seed pairs; uses all five students)
  nohup python3 online2.py --ckpt "results2/P_hard/seed{s}/best.pt"   --seeds 3 4 --iters 450 $ONL --tag ft_hard > logs/ft_hard_34.out 2>&1 &
  nohup python3 online2.py --ckpt "results2/Q_strong/seed{s}/best.pt" --seeds 3 4 --iters 450 $ONL --tag ft_bc   > logs/ft_bc_34.out 2>&1 &
  echo "6 jobs started (4 with 3 seeds, 2 with 2). Evaluate on the test set with online_test_eval.py --tags ft_L125_pairs ft_P0_pairs ft_P05_pairs ft_P_rand ft_hard ft_bc ..." ;;

heads)
  # P2 S5: from scratch with the warm starts' own heads (MDN K=5 + chunk), random weights, 450 it, 3 seeds
  [ -f online2_heads.py ] || python3 make_online2_heads.py
  for s in 0 1 2; do
    nohup python3 online2_heads.py --ckpt "results2/P_hard/seed{s}/best.pt" --seeds $s --scratch --scratch_heads --iters 450 $ONL \
        --tag ft_scratch_heads > logs/ft_scratch_heads_$s.out 2>&1 &
  done ;;

timing)
  # P1 S5 / P2 S4: wall clock of both routes on the SAME machine (one core each, as in the online runs).
  /usr/bin/time -v python3 student.py --name T_dagger --seed 9 --k 6 --k_a 6 --bcast 6 $STU 2> logs/time_dagger.txt
  /usr/bin/time -v python3 online2.py --ckpt "results2/Q_strong/seed{s}/best.pt" --seeds 0 --iters 450 $ONL --tag T_online 2> logs/time_online.txt
  grep -H "Elapsed (wall clock)" logs/time_dagger.txt logs/time_online.txt
  echo "remove afterwards: rm -r results2/T_dagger results2/online/T_online" ;;

status)
  ls results2/online | grep -E "^(ft_|scratch_k|T_online)" || true
  pgrep -fa "online2|student.py|j_noise" | cut -c1-120 || true ;;

*) sed -n 2,16p "$0" ;;
esac
