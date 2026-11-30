#!/usr/bin/env bash
set -euo pipefail
base=/share/home/tm895190319640000/a892082250/code
scripts="$base/supermimic_runs"
run="$scripts/lafan1_fig4a_1119"
motions="$scripts/lafan1_official_smoke_1119/packed"
python="$scripts/setup/.venv/bin/python"
mkdir -p "$run" /tmp/sm_lafan1_cache
cd "$run"
exec 9>run.lock
flock -n 9
stage() { printf '%s %s\n' "$1" "$(date -Is)" | tee stage.txt; }
trap 'rc=$?; stage "failed ($rc)"; exit "$rc"' ERR
export PYTHONPATH="$base/supermimic/src:$base/mjlab_research/src"
export WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CACHE_DIR=/tmp/sm_lafan1_cache/inductor
export TRITON_CACHE_DIR=/tmp/sm_lafan1_cache/triton WARP_CACHE_PATH=/tmp/sm_lafan1_cache/warp
common=(SuperMimic-GenCoord-G1 --device cuda:0 --motion-file "$motions" --env.seed 1234 --runner.actor-obs proprio --runner.history-length 10)

stage smoke_training
mkdir -p smoke
(
    cd smoke
    "$python" "$scripts/sm_train_lafan.py" "${common[@]}" --num-envs 64 \
        --runner.run-name lafan1_fig4a_smoke --runner.max-iterations 17 --runner.save-interval 16 \
        --runner.log-interval 4 --runner.buffer-size 64 --runner.wm.num-batches 1 \
        --runner.wm.batch-size 64 --runner.policy.batch-size 64 > train.log 2>&1
    test -s checkpoints/000000016/world_model.pt
)

stage full_training
mkdir -p full
(
    cd full
    SM_TRAIN_SECONDS=10800 "$python" "$scripts/sm_train_lafan.py" "${common[@]}" --num-envs 4096 \
        --runner.run-name lafan1_fig4a --runner.max-iterations 320001 \
        --runner.log-interval 100 --runner.save-interval 4000 > train.log 2>&1
)

stage evaluating
"$python" "$scripts/sm_eval_lafan.py" "$motions" "$run/full/checkpoints" "$run/evaluation" > evaluation.log 2>&1
stage complete
