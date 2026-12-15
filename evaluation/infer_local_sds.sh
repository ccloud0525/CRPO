#!/bin/bash
set -euo pipefail

# Activate the Conda environment
CONDA_PATH="${CONDA_PATH:-/path/to/conda}"
CONDA_ENV="${CONDA_ENV:-crpo}"
source "$CONDA_PATH/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# Switch to the script's directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "Switched to directory: $SCRIPT_DIR"

# Set Python environment
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# datasets
data_names=(
    "hle"
    "gaia"
)

# Reasoning model endpoints
infer_endpoints=(
    "http://localhost:8002/v1"
    "http://localhost:8003/v1"
)  
ENDPOINTS=$(echo "${infer_endpoints[@]}" | tr '\n' ' ')

SAMPLE_TIMEOUT=1500  # Timeout for one sample

EXP_NAME="<your_exp_name>"
MODEL_PATH="<your model path>"
OUTPUT_PATH="<your output path>"
DATA_PATH="data"                       
TURNS="1 2 3 4 5"  # Inference turns

with_tools=true
if [ "$with_tools" = true ]; then
    PROMPT_TYPE="code_search"          # Prompt type (code_search, search, math, base)
    MAX_PYTHON_TIMES=5                 # Max Python tool invocation times
    MAX_SEARCH_TIMES=10                # Max search tool invocation times
else
    PROMPT_TYPE="base"                 # Prompt type (code_search, search, math, base)
    MAX_PYTHON_TIMES=0                 # Max Python tool invocation times
    MAX_SEARCH_TIMES=0                 # Max search tool invocation times
fi

# Inference Mode
INFER_MODE=completion_sds   # `completion_sds` (with web browser), 'default' (without web browser)


# VLLM config
echo "Inference endpoints: $ENDPOINTS"
API_KEYS=""                     # API keys list, corresponds to endpoints; empty means default "EMPTY"
DEFAULT_MODEL="Qwen2.5-7B-Instruct"  # Default model name

# Generation parameters
TEMPERATURE=0.6                      # Temperature parameter
MAX_TOKENS=4096                     # Max tokens to generate
TOP_P=0.95                          # Top-p truncation
TOP_K=20                           # Top-k truncation
MIN_P=0.0                          # Minimum probability threshold
REPETITION_PENALTY=1.1             # Repetition penalty factor
INCLUDE_STOP_STR=true              # Whether to include stop string in output
TEMPERATURE=0.6

# Inference configuration
BATCH_SIZE=8                       # Batch size
MAX_CONCURRENT=50                  # Max concurrent requests
COUNTS=500                        # Number of samples to process

# Tool configurations
PYTHON_MAX_CONCURRENT=32                        # Max concurrent Python executor
BING_API_KEY="${BRIGHTDATA_API_KEY:?Set BRIGHTDATA_API_KEY}"
BING_ZONE="${BRIGHTDATA_ZONE:?Set BRIGHTDATA_ZONE}"
SEARCH_MAX_RESULTS=10                            # Max number of search results
SEARCH_RESULT_LENGTH=1000                        # Max length per search result
BING_REQUESTS_PER_SECOND=32.0                    # Max Bing search requests per second
BING_MAX_RETRIES=3                              # Max Bing search retries
BING_RETRY_DELAY=1.0                            # Bing search retry delay (seconds)

# Simple deep search config
SUMM_MODEL_URLS="http://localhost:8004/v1 http://localhost:8005/v1"
SUMM_MODEL_NAME="Qwen2.5-72B-Instruct"
SUMM_MODEL_PATH="<summ model path>"
SEARCH_CACHE_FILE="search_cache.db"
URL_CACHE_FILE="search_url_cache.db"

read -r -a turns <<< "$TURNS"
read -r -a summary_endpoints <<< "$SUMM_MODEL_URLS"
CMD=(
    python -u infer.py
    --endpoints "${infer_endpoints[@]}"
    --model_path "$MODEL_PATH"
    --default_model "$DEFAULT_MODEL"
    --infer_mode "$INFER_MODE"
    --temperature "$TEMPERATURE"
    --max_tokens "$MAX_TOKENS"
    --top_p "$TOP_P"
    --top_k "$TOP_K"
    --min_p "$MIN_P"
    --repetition_penalty "$REPETITION_PENALTY"
    --include_stop_str_in_output "$INCLUDE_STOP_STR"
    --max_concurrent_requests "$MAX_CONCURRENT"
    --dataset_name "${data_names[@]}"
    --output_path "$OUTPUT_PATH"
    --prompt_type "$PROMPT_TYPE"
    --counts "$COUNTS"
    --max_python_times "$MAX_PYTHON_TIMES"
    --max_search_times "$MAX_SEARCH_TIMES"
    --sample_timeout "$SAMPLE_TIMEOUT"
    --conda_path "$CONDA_PATH"
    --conda_env "$CONDA_ENV"
    --python_max_concurrent "$PYTHON_MAX_CONCURRENT"
    --bing_api_key "$BING_API_KEY"
    --bing_zone "$BING_ZONE"
    --search_max_results "$SEARCH_MAX_RESULTS"
    --search_result_length "$SEARCH_RESULT_LENGTH"
    --bing_requests_per_second "$BING_REQUESTS_PER_SECOND"
    --bing_max_retries "$BING_MAX_RETRIES"
    --bing_retry_delay "$BING_RETRY_DELAY"
    --summ_model_urls "${summary_endpoints[@]}"
    --summ_model_name "$SUMM_MODEL_NAME"
    --summ_model_path "$SUMM_MODEL_PATH"
    --search_cache_file "$SEARCH_CACHE_FILE"
    --url_cache_file "$URL_CACHE_FILE"
    --turns "${turns[@]}"
)
if [[ -n "$API_KEYS" ]]; then
    read -r -a api_keys <<< "$API_KEYS"
    CMD+=(--api_keys "${api_keys[@]}")
fi
if [[ -n "$DATA_PATH" ]]; then
    CMD+=(--data_path "$DATA_PATH")
fi

OUTPUT_DIR=$(dirname "$OUTPUT_PATH")
mkdir -p "$OUTPUT_DIR" logs
echo "Created output directory: $OUTPUT_DIR"

"${CMD[@]}" 2>&1 | tee logs/infer.log
