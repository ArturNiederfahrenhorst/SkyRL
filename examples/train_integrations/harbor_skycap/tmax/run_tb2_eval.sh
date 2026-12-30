set -ex

# Evaluates a model on Terminal-Bench 2.0 with Tmax's protocol: 89 tasks x 3 trials, Tmax's agent at its published
# settings (temperature 0.7, top-p 0.95), each task's own time limits. Uses 1 node with 8 GPUs.
#
#   ENV_FILE=/path/to/tmax.env bash examples/train_integrations/harbor_skycap/tmax/run_tb2_eval.sh <model>
#
# <model> is a Hugging Face name or an export of run_tmax.sh: <run dir>/exports/global_step_500/policy

MODEL="${1:?a Hugging Face model or an export directory}"
: "${ENV_FILE:?set ENV_FILE to an env file with DAYTONA_API_KEY}"
STORAGE_ROOT="${STORAGE_ROOT:-/mnt/cluster_storage/tmax}"
DATA_DIR="${DATA_DIR:-$STORAGE_ROOT/data}"
EVAL_NAME="${EVAL_NAME:-tb2-$(date -u +%m%d-%H%M%S)}"
EVAL_DIR="$STORAGE_ROOT/evals"
NUM_GPUS="${NUM_GPUS:-8}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-48}"
PORT="${PORT:-8124}"

TMAX_COMMIT=2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3
# Tmax's copy of Qwen3.5-4B has the same tokenizer, with a chat template that keeps the thinking of earlier turns.
TOKENIZER=hamishivi/Qwen3.5-4B
mkdir -p "$EVAL_DIR"

# --language-model-only skips the vision tower, which run_tmax.sh's exports (language_model_only=true) don't hold.
uv run --isolated --frozen --extra megatron --env-file "$ENV_FILE" vllm serve "$MODEL" \
  --served-model-name policy --tokenizer "$TOKENIZER" --port "$PORT" --data-parallel-size "$NUM_GPUS" \
  --max-model-len 65536 --gpu-memory-utilization 0.9 --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml > "$EVAL_DIR/$EVAL_NAME.vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
until curl -sf "http://localhost:$PORT/v1/models" > /dev/null; do
  kill -0 $SERVER || { tail -n 50 "$EVAL_DIR/$EVAL_NAME.vllm.log"; exit 1; }
  sleep 10
done

# The training agent without Tmax's training-only limits: that leaves the published agent, plus the command wrapper
# that keeps a backgrounded server from blocking the sandbox until the trial times out.
PYTHONPATH="$PWD" uv run --isolated --frozen --extra harbor --with "git+https://github.com/hamishivi/tmax@$TMAX_COMMIT" \
  --with "harbor[daytona,modal]==0.14.0" --env-file "$ENV_FILE" \
  harbor run -p "$DATA_DIR/tb2" -k 3 -n "$MAX_CONCURRENCY" -e daytona \
  --agent-import-path examples.train_integrations.harbor_skycap.tmax.tmax_agent:TmaxTrainingAgent \
  --ak end_on_command_timeout=false --ak command_memory_limit_kb=0 --ak limit_command_threads=false \
  -m hosted_vllm/policy --ak api_base="http://localhost:$PORT/v1" \
  --ek auto_stop_interval_mins=30 --ek auto_delete_interval_mins=0 \
  -o "$EVAL_DIR" --job-name "$EVAL_NAME"
