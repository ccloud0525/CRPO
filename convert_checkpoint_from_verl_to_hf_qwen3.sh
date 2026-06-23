

# 使用空格分隔的数字列表
for i in 145 150 155; do

    checkpoint_dir="<your_path_to_CRPO>/ckpt/CRPO_Qwen2.5-7B-Reasoning/global_step_${i}/actor"

    BASE_MODEL="<your_base_model_dir>/Qwen2.5-7B-ARPO"

    target_dir="<your_path_to_CRPO>/merged_ckpt/CRPO_Qwen2.5-7B-Reasoning/global_step_${i}"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --hf_model_path "$BASE_MODEL" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done


for i in 130 135 140; do

    checkpoint_dir="<your_path_to_CRPO>/ckpt/CRPO_Qwen2.5-3B-Reasoning/global_step_${i}/actor"

    BASE_MODEL="<your_base_model_dir>/Qwen2.5-3B-ARPO"

    target_dir="<your_path_to_CRPO>/merged_ckpt/CRPO_Qwen2.5-3B-Reasoning/global_step_${i}"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --hf_model_path "$BASE_MODEL" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done

for i in 145 150 155; do

    checkpoint_dir="<your_path_to_CRPO>/ckpt/CRPO_Llama3.1-8B-Reasoning/global_step_${i}/actor"

    BASE_MODEL="<your_base_model_dir>/Llama3.1-8B-ARPO"

    target_dir="<your_path_to_CRPO>/merged_ckpt/CRPO_Llama3.1-8B-Reasoning/global_step_${i}"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --hf_model_path "$BASE_MODEL" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done

for i in 15 16; do

    checkpoint_dir="<your_path_to_CRPO>/ckpt/CRPO_Qwen3-8B-DeepResearch/global_step_${i}/actor"

    BASE_MODEL="<your_base_model_dir>/Qwen3-8B-ARPO-DeepResearch"

    target_dir="<your_path_to_CRPO>/merged_ckpt/CRPO-Qwen3-8B-DeepResearch/global_step_${i}"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --hf_model_path "$BASE_MODEL" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done

for i in 30 32; do

    checkpoint_dir="<your_path_to_CRPO>/ckpt/CRPO_Qwen3-14B-DeepResearch/global_step_${i}/actor"

    BASE_MODEL="<your_base_model_dir>/Qwen3-14B-ARPO-DeepResearch"

    target_dir="<your_path_to_CRPO>/merged_ckpt/CRPO-Qwen3-14B-DeepResearch/global_step_${i}"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --hf_model_path "$BASE_MODEL" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done

