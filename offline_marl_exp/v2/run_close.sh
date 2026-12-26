#!/usr/bin/env bash
# run_close.sh -- the last two runs for the audits (paper 2: weaker starts to 4,500 it; paper 1: DAgger scale study).
# Put next to online2.py and student.py (the v2 folder). CPU only; every job uses one core.
#
#   bash run_close.sh smoke      # ~5 minutes: one tiny run of each kind; send me any traceback
#   bash run_close.sh start      # starts all 24 jobs in the background (12 + 12)
#   bash run_close.sh weak       # only the 12 paper-2 jobs   (each ~6 h on one core)
#   bash run_close.sh scale      # only the 12 paper-1 jobs   (each ~17-30 h on one core)
#   bash run_close.sh status     # progress
#   bash run_close.sh eval_weak  # after the 12 weak jobs end: frozen test set (n = 1,024)
#   bash run_close.sh eval_scale # after the 12 scale jobs end: development set (n = 256), as Table 10
#
# Flags are copied from run_long.sh (ft_*_4500), run_audit.sh ft_more (the four weaker starts),
# results2/scope*.log (the behavior-cloning scale students) and jobs_k.txt (DAgger settings).
# Written without being executed by its author. Run `smoke` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results2/online results2/final
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ONL="--arms masked --lr_actor 3e-4 --critic_warmup 100 --init_std 0.2 --final --out results2/online"
WEAK="P05_pairs P_rand P0_pairs L125_pairs"            # the four weaker offline starts of paper 2, Table 5
DAG="--rounds 8 --scen 256 --epochs_round 30 --beta0 0.5 --noise 0.05 --head mdn --d 128 --mdn_k 5 --chunk 4 --epochs0 300 --device cpu"
E866="--train_data data/expert_train_8_6_28.pt  --val_data data/expert_val_8_6_28.pt  --n_agents 8  --n_users 32 --n_channels 6 --world 28 --alpha 2.5"
E1244="--train_data data/expert_train_12_4_24.pt --val_data data/expert_val_12_4_24.pt --n_agents 12 --n_users 48 --n_channels 4 --world 24 --alpha 2.5"
# The deployed environment (8,3,20) needs no new students: A7 (k = 6) and A8_kinf (full) are DAgger students
# trained on the same data with bcast = 0, five seeds each. They are only re-scored on the development set.

weak() {
  for name in $WEAK; do for s in 0 1 2; do
    nohup python3 online2.py --ckpt "results2/${name}/seed{s}/best.pt" --seeds $s --iters 4500 $ONL \
        --tag ft_${name}_4500 > logs/ft_${name}_4500_$s.out 2>&1 &
  done; done
}
scale() {
  for s in 0 1 2; do
    nohup python3 student.py --name E6_rad_D  --seed $s --k 6   --k_a -1 --bcast 0 $DAG $E866  > logs/E6_rad_D_$s.out  2>&1 &
    nohup python3 student.py --name E6_full_D --seed $s --k inf          --bcast 0 $DAG $E866  > logs/E6_full_D_$s.out 2>&1 &
    nohup python3 student.py --name E4_rad_D  --seed $s --k 6   --k_a -1 --bcast 0 $DAG $E1244 > logs/E4_rad_D_$s.out  2>&1 &
    nohup python3 student.py --name E4_full_D --seed $s --k inf          --bcast 0 $DAG $E1244 > logs/E4_full_D_$s.out 2>&1 &
  done
}

case "${1:-help}" in
smoke)
  python3 online2.py --ckpt "results2/P05_pairs/seed{s}/best.pt" --seeds 0 --iters 30 \
      --arms masked --lr_actor 3e-4 --critic_warmup 15 --init_std 0.2 --out results2/online --tag SMOKE_close
  python3 student.py --name SMOKE_E4D --seed 0 --k 6 --k_a -1 --bcast 0 $DAG $E1244 --smoke --force
  echo "smoke OK -- remove:  rm -r results2/online/SMOKE_close results2/SMOKE_E4D" ;;
weak)  weak;  sleep 5; echo "running: $(pgrep -fc 'online2.py' || true) online2 jobs" ;;
scale) scale; sleep 5; echo "running: $(pgrep -fc 'student.py' || true) student jobs" ;;
start) weak; scale; sleep 5
  echo "running: $(pgrep -fc 'online2.py' || true) online2 + $(pgrep -fc 'student.py' || true) student jobs (expect 12 + 12)" ;;
status)
  for name in $WEAK; do for s in 0 1 2; do
    f=results2/online/ft_${name}_4500/log_masked_seed$s.txt
    printf "%-22s s%s  " ft_${name}_4500 $s; if [ -f "$f" ]; then tail -1 "$f" | cut -c1-100; else echo "(no log yet)"; fi
  done; done
  for n in E6_rad_D E6_full_D E4_rad_D E4_full_D; do for s in 0 1 2; do
    printf "%-10s s%s  " $n $s; tail -1 logs/${n}_$s.out 2>/dev/null | cut -c1-100 || echo "(no log yet)"
  done; done
  echo "running: $(pgrep -fc 'online2.py' || true) online2, $(pgrep -fc 'student.py' || true) student"
  echo "done: $(ls results2/online/ft_*_4500/run_masked_seed*.npz 2>/dev/null | grep -vc 'ft_hard\|ft_scratch' || true)/12 weak runs, $(ls results2/E[46]_*_D/seed*/summary.json 2>/dev/null | wc -l)/12 students" ;;
eval_weak)
  MAP=""; TAGS=""
  for name in $WEAK; do TAGS="$TAGS ft_${name}_4500"; MAP="$MAP ft_${name}_4500=results2/${name}/seed{s}/best.pt"; done
  python3 online_test_eval.py --tags $TAGS --seed0 900000 --n 1024 --planner strong++ \
      --ckpt_map $MAP --start_names $WEAK --out results2/final/ft_weak_4500_test.json
  echo "send me results2/final/ft_weak_4500_test.json" ;;
eval_scale)
  python3 final_eval.py --names A7 A8_kinf        --seed0 800000 --n 256 --planner strong --tag scope_base_D
  python3 final_eval.py --names E6_rad_D E6_full_D --seed0 800000 --n 256 --planner strong --tag scope_866_D \
      --n_agents 8  --n_users 32 --n_channels 6 --world 28 --alpha 2.5
  python3 final_eval.py --names E4_rad_D E4_full_D --seed0 800000 --n 256 --planner strong --tag scope_1244_D \
      --n_agents 12 --n_users 48 --n_channels 4 --world 24 --alpha 2.5
  echo "send me results2/final/final_eval_scope_{base,866,1244}_D_strong.json" ;;
*) sed -n 2,16p "$0" ;;
esac
