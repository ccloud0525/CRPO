#!/bin/bash
set -euo pipefail

# Change to the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "Switched to directory: $SCRIPT_DIR"

# Set Python environment
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Evaluation configuration parameters
USE_LLM=true                               # Whether to use LLM for equivalence evaluation
API_BASE_URL="http://localhost:8001/v1"   # Base URL of the LLM API
MODEL_NAME="Qwen2.5-72B-Instruct"         # Name of the LLM evaluation model
CONCURRENT_LIMIT=50                        # Limit of concurrent evaluations
TIMEOUT=3600                              # Total evaluation timeout (seconds)

# Build command line arguments
CMD=(python evaluate.py
    --output_path "$OUTPUT_PATH"
    --task "$TASK"
    --concurrent_limit "$CONCURRENT_LIMIT"
    --timeout "$TIMEOUT"
)

# If LLM evaluation is enabled, add related parameters
if [ "$USE_LLM" = true ]; then
    CMD+=(--use_llm)
    
    # Add API_BASE_URL parameter if not empty
    if [ ! -z "$API_BASE_URL" ]; then
        CMD+=(--api_base_url "$API_BASE_URL")
    fi
    
    # Add MODEL_NAME parameter if not empty
    if [ ! -z "$MODEL_NAME" ]; then
        CMD+=(--model_name "$MODEL_NAME")
    fi
fi

# Execute command
mkdir -p logs
"${CMD[@]}" 2>&1 | tee logs/evaluate.log