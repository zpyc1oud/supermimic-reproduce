#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
scripts="$root/supermimic_runs"
prior="$scripts/lafan1_fig4a_1119"
motions="$scripts/lafan1_official_smoke_1119/packed"
python="$scripts/setup/.venv/bin/python"
work="$scripts/gradient_study_1201"
mkdir -p "$work"
cd "$work"
exec 9>run.lock
flock -n 9
export PYTHONPATH="$root/supermimic/src:$root/mjlab_research/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=disable TORCHINDUCTOR_COMPILE_THREADS=4 WANDB_MODE=offline
export SM_STUDY_CHECKPOINT="$prior/full/checkpoints/000004000"
if [[ ! -s imagined_results.json ]] || ! "$python" -c 'import json; assert len(json.load(open("imagined_results.json"))) == 9'; then
    "$python" "$scripts/gradient_ablation.py" SuperMimic-GenCoord-G1 --device cuda:0 \
        --motion-file "$motions" --env.seed 1234 --num-envs 128 --runner.actor-obs proprio \
        --runner.history-length 10 --runner.buffer-size 128 --runner.policy.batch-size 128 > train.log 2>&1
fi
"$python" "$scripts/sm_eval_lafan.py" "$motions" "$work/checkpoints" "$work/evaluation" > evaluation.log 2>&1
date -Is > complete.txt
