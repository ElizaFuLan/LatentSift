#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
R2E_DIR=${R2E_DIR:?path to the patched R2E-Gym checkout}
MODEL=${MODEL:-agentica-org/DeepSWE-Preview}
LLM_NAME=${LLM_NAME:-openai/agentica-org/DeepSWE-Preview}
DATASET=${DATASET:-R2E-Gym/SWE-Bench-Verified}
SPLIT=${SPLIT:-test}
BACKEND=${BACKEND:-docker}
GPUS_PER_REPLICA=${GPUS_PER_REPLICA:-1}
PORT=${PORT:-8000}
N_RUNS=${N_RUNS:-16}
N_TASKS=${N_TASKS:-500}
MAX_STEPS=${MAX_STEPS:-100}
WORKERS=${WORKERS:-48}
mkdir -p "${TRAJ_DIR:-./traj/deepswe}" "${FRAG_DIR:-./states/frag/deepswe}"
TRAJ_DIR=$(cd "${TRAJ_DIR:-./traj/deepswe}" && pwd)
FRAG_DIR=$(cd "${FRAG_DIR:-./states/frag/deepswe}" && pwd)
export MAX_CONTEXT_LEN=65536

TOKEN=$$.$RANDOM
python "$HERE/serve_policy.py" --model "$MODEL" --port $PORT --max_model_len $MAX_CONTEXT_LEN \
    --fragments_dir "$FRAG_DIR" --gpus_per_replica $GPUS_PER_REPLICA --health_token $TOKEN &
SERVER_PID=$!
# on exit, stop the server and give it up to two minutes to write its last fragments
stop_server() {
    kill $SERVER_PID 2>/dev/null || return 0
    for _ in $(seq 120); do kill -0 $SERVER_PID 2>/dev/null || return 0; sleep 1; done
    kill -9 $SERVER_PID 2>/dev/null || true
    echo "serve_policy.py did not stop within 120 s and was killed; fragments it had not written are lost" >&2
    return 1
}
trap 'rc=$?; trap "" HUP INT TERM; stop_server || [ $rc -ne 0 ] || rc=1; exit $rc' EXIT
trap 'exit 1' HUP INT TERM
# wait until this server answers (another process may already listen on PORT)
until [[ "$(curl -sf -m 10 http://localhost:$PORT/health)" == *"\"token\": \"$TOKEN\""* ]]; do
    kill -0 $SERVER_PID 2>/dev/null || { echo "serve_policy.py exited" >&2; exit 1; }
    sleep 10
done

cd "$R2E_DIR"
for RUN in $(seq 1 $N_RUNS); do
    LLM_BASE_URL=http://localhost:$PORT/v1 OPENAI_API_KEY=dummy \
    python src/r2egym/agenthub/run/edit.py runagent_multiple \
        --traj_dir "$TRAJ_DIR" --exp_name "deepswe_run${RUN}_T1.0" \
        --dataset "$DATASET" --split "$SPLIT" --start_idx 0 --k $N_TASKS \
        --llm_name "$LLM_NAME" --scaffold r2egym --use_fn_calling False \
        --temperature 1.0 --max_steps_absolute $MAX_STEPS --max_tokens 65536 \
        --max_reward_calc_time 1200 --backend $BACKEND --max_workers $WORKERS
    kill -0 $SERVER_PID 2>/dev/null || { echo "serve_policy.py exited during run $RUN" >&2; exit 1; }
done
