#!/bin/bash
set -eo pipefail

declare -A task_map=(
    ["aime24"]="math"
    ["aime25"]="math"
    ["math500"]="math"
    ["gsm8k"]="math"
    ["math"]="math"
    ["webwalker"]="qa"
    ["hotpotqa"]="qa"
    ["2wiki"]="qa"
    ["bamboogle"]="qa"
    ["musique"]="qa"
    ["hle"]="qa"
    ["gaia"]="qa"
    ["SimpleQA"]="qa"
    ["xbench"]="qa"
)

: "${OUTPUT_DIR:?Set OUTPUT_DIR to your generation directory}"


find "$OUTPUT_DIR" -type f -name '*_output_*.json' -print0 | while IFS= read -r -d '' file_path; do
    filename="${file_path##*/}"
    [[ "$filename" =~ ^(.+)_output_[0-9]+\.json$ ]] || continue
    dataset_name="${BASH_REMATCH[1]}"
    task="${task_map[$dataset_name]}"

    if [ -z "$task" ]; then
        echo "Unknown dataset: $dataset_name. Skipping..."
        continue
    fi

    echo "Evaluating $dataset_name (task: $task)..."

    OUTPUT_PATH="$file_path" TASK="$task" bash evaluate.sh

    echo "Finished evaluating $dataset_name"
    echo "-----------------------------------"
done
