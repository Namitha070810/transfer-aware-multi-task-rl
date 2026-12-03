#!/bin/bash
# Wait for the B4 offline matrix, then run the static-matrix variant of the transfer-aware scheduler.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "run_transfer_matrix.py --setup B4" >/dev/null; do sleep 60; done
[ -f results/transfer_b4/matrix.npy ] || { echo "matrix missing"; exit 1; }
PYTHONPATH=. ./.venv/bin/python scripts/run_sweep.py --experiment ablation_b4 --schedulers transfer_aware_static \
  --seeds 0,1,2 --parallel 5 --override suite=suite_b4 trainer.total_steps=400000 trainer.eval_episodes=10 \
  trainer.replay_mode=weighted ++scheduler.static_matrix=results/transfer_b4/matrix.npy
echo "static variant finished $(date +%H:%M)"
