<h1 align="center">CRPO</h1>

<p align="center">
  <strong>Contrastive Reinforced Policy Optimization via Privileged Self-Distillation</strong><br>
  Official implementation · Accepted at <strong>AAAI 2027</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2607.28026"><img src="https://img.shields.io/badge/arXiv-2607.28026-B31B1B" alt="Paper PDF: arXiv 2607.28026"></a>
  <a href="https://github.com/volcengine/verl"><img src="https://img.shields.io/badge/Training-verl-2864B4" alt="Training framework: verl"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-287A5C" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2607.28026">Paper</a> ·
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

**When should a language model imitate a teacher that already knows the answer?** CRPO compares a student's uncertainty with that of a self-teacher that can see successful attempts and tool feedback. It uses the difference to decide which token predictions to imitate and which to move away from. **CRPO\*** adds a trajectory-level GRPO reward to the same contrastive objective.

<p align="center">
  <img src="docs/overview.png" width="100%" alt="CRPO pipeline: the policy samples a group of trajectories, a verifier supplies feedback to the self-teacher, and the entropy gap partitions generated tokens for contrastive learning. Only CRPO* adds GRPO.">
</p>

## Results

Scores reported in the [paper](https://arxiv.org/pdf/2607.28026), not measurements from the example launchers. Higher is better. The reasoning score averages ten math and knowledge-intensive QA benchmarks; GAIA is a separate deep-search benchmark.

| Backbone | Benchmark | GRPO | CRPO | CRPO\* |
| :--- | :--- | ---: | ---: | ---: |
| Qwen2.5-3B-Instruct | Reasoning average | 50.4 | 53.8 | **54.9** |
| Llama3.1-8B-Instruct | Reasoning average | 51.1 | 56.9 | **58.5** |
| Qwen2.5-7B-Instruct | Reasoning average | 56.5 | 59.6 | **60.7** |
| Qwen3-8B | GAIA | 32.0 | 44.7 | **47.6** |
| Qwen3-14B | GAIA | 36.9 | 48.5 | **50.5** |

## Method

1. **Sample a group.** For each prompt $`x`$, generate $`G`$ rollouts. The student sees $`S_{i,t}=(x,y_{i,\lt t})`$. The self-teacher sees $`T_{i,t}=(x,f_i,y_{i,\lt t})`$, where $`f_i`$ contains a successful peer solution or environment feedback. Tool outputs remain in the context but receive no loss.
2. **Rank generated positions.** For each eligible position, compute the signed entropy gap $`\Delta_{i,t}=\widehat{H}_K(s)-\widehat{H}_K(q)`$ between the student distribution $`s`$ and the detached teacher distribution $`q`$. Across the same prompt's rollouts, positions at or below the 30th percentile form the positive set $`\mathcal{P}_x`$. The remaining eligible positions are negatives.
3. **Contrast the two sets.** Let $`\mathcal{M}_x`$ contain all eligible positions and $`\mathrm{sim}_{i,t}=-\widehat{\mathrm{KL}}_K(s\Vert q)`$. Average the following loss over prompt groups with feedback:

```math
\mathcal{L}_{\mathrm{CRPO}}(x)
=-\log\frac{\sum_{(i,t)\in\mathcal{P}_x}\exp(\mathrm{sim}_{i,t}/\tau)}
{\sum_{(i,t)\in\mathcal{M}_x}\exp(\mathrm{sim}_{i,t}/\tau)}.
```

Minimizing the loss brings the student closer to the teacher at positive positions and pushes it away at negative positions. Selection is detached. The numerator sums the positive terms without dividing by the number of positives.

**CRPO** uses this loss alone. **CRPO\*** adds clipped GRPO with no frozen-reference KL penalty:

```math
\mathcal{L}_{\mathrm{CRPO}^{*}}
= \mathcal{L}_{\mathrm{GRPO},\,\beta=0}+\lambda\mathcal{L}_{\mathrm{CRPO}}.
```

<details>
<summary><strong>How the shared top-K support, tail probabilities and EMA teacher work</strong></summary>

At each position, $`s=\pi_\theta(\cdot\mid S_{i,t})`$ and $`q=\mathrm{sg}(\pi_{\theta'}(\cdot\mid T_{i,t}))`$, where $`\mathrm{sg}`$ stops the teacher gradient. Choose $`\mathcal{V}_K=\mathrm{TopK}(s)`$ **from the student**. Evaluate both distributions at the same indices and combine the remaining vocabulary into one tail symbol:

```math
\begin{aligned}
s_{\mathrm{tail}} &= 1-\sum_{v\in\mathcal{V}_K}s_v, \\
q_{\mathrm{tail}} &= 1-\sum_{v\in\mathcal{V}_K}q_v.
\end{aligned}
```

The resulting $`K+1`$ probabilities preserve the original mass. Both reverse KL and predictive entropy include the tail:

```math
\begin{aligned}
\widehat{\mathrm{KL}}_K(s\Vert q)
&= \sum_{v\in\mathcal{V}_K}s_v\log\frac{s_v}{q_v} \\
&\quad + s_{\mathrm{tail}}\log\frac{s_{\mathrm{tail}}}{q_{\mathrm{tail}}}.
\end{aligned}
```

```math
\begin{aligned}
\widehat{H}_K(r)
&= -\sum_{v\in\mathcal{V}_K}r_v\log r_v \\
&\quad - r_{\mathrm{tail}}\log r_{\mathrm{tail}},
\qquad r\in\{s,q\}.
\end{aligned}
```

The teacher starts from the student checkpoint. After a successful optimizer step, the default implementation updates the teacher parameters by exponential moving average (EMA):

```math
\theta'\leftarrow(1-\alpha)\theta'+\alpha\theta.
```

EMA is a parameter-space approximation, not the exact distribution-space trust-region solution $`q^*\propto\pi_{\theta_{\mathrm{ref}}}^{1-\alpha}\pi_\theta^{\alpha}`$ derived in the appendix.

</details>

**Code:** [Objectives](verl/trainer/ppo/core_algos.py) · [Two-pass actor update](verl/workers/actor/dp_actor.py) · [Teacher prompts and grouping](verl/trainer/ppo/ray_trainer.py) · [Rewards](verl/utils/reward_score/deep_research.py) · [Tools](verl/workers/agent/tools)

## Setup

The [training launchers](scripts) start at the RL stage. **Bring your own SFT checkpoint and training Parquet files.** The repository includes [evaluation inputs](evaluation/data), but not the trained CRPO weights or exact training mixtures. To evaluate an existing model, skip to [Evaluation](#evaluation).

> [!WARNING]
> The Python tool executes model-generated code as the current user. A Conda environment is **not** a sandbox. Run training and evaluation in an isolated environment with restricted filesystem access, network access and credentials.

### Install the training environment

Use Linux, NVIDIA GPUs, Conda and a CUDA toolkit compatible with the installed PyTorch build. From the repository root:

```bash
conda create -n crpo python=3.10 -y
conda activate crpo
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'setuptools<81' numpy==2.2.6 vllm==0.8.4 transformers==4.51.3 langid requests
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Keep NumPy below 2.4 for this version of verl: its `DataProto` helpers still use the removed `np.reshape(newshape=...)` keyword.

### Prepare data and tools

- **Data:** follow the [verl Parquet schema](verl/utils/dataset/README.md). Each row needs `prompt` (chat messages), `data_source` and `reward_model.ground_truth` (an answer or list of aliases). Use instructions compatible with the CRPO scoring format below, rather than the dataset guide's `####` example.
- **Responses:** use paired `<think>...</think>` blocks. The environment follows each `<search>` or `<python>` call with a `<result>` block. Finish with `<answer>\boxed{...}</answer>`. The training verifier scores normalized token F1, with a 0.1 bonus for using both tools on an answer with nonzero F1. Partial credit does not qualify a rollout as a successful teacher example.
- **Python:** set `conda_path` and `conda_env` in the selected YAML under `actor_rollout_ref.rollout.tools.tool_instances.python.params`. The executable is `<conda_path>/envs/<conda_env>/bin/python`.
- **Search:** all three launchers use Bing through the [Bright Data SERP API](https://brightdata.com/products/serp-api). Export `BRIGHTDATA_API_KEY` and `BRIGHTDATA_ZONE` in the job environment. Set `SEARCH_CACHE_PATH` to a writable JSON file location if the default `search_cache/search_cache.json` is unsuitable.

## Training

Choose one single-node preset. Edit `ACTOR_MODEL_PATH`, `TRAIN_FILES`, `VALID_FILES` and `SAVE_PATH` in the launcher, then configure its Python tool as described above. Use `WANDB_MODE=offline` for local logging or configure your Weights & Biases account.

| Launcher | GPUs | Batch / mini-batch | Rollouts / initial | Response limit | Epochs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [7B reasoning](scripts/CRPO_7B_Reasoning_1node.sh) | 4 | 128 / 16 | 16 / 8 | 4,096 | 2 |
| [8B deep search](scripts/CRPO_8B_Deepsearch_1node.sh) | 8 | 128 / 16 | 16 / 8 | 10,000 | 5 |
| [14B deep search](scripts/CRPO_14b_Deepsearch_1node.sh) | 8 | 64 / 8 | 12 / 6 | 6,192 | 5 |

```bash
# Standalone CRPO (default)
bash scripts/CRPO_7B_Reasoning_1node.sh

# Alternatively, train CRPO* with the outcome-level objective
COMBINE_GRPO=True bash scripts/CRPO_8B_Deepsearch_1node.sh
```

These scripts are examples, not exact hardware reproductions. The paper uses **16 H800 GPUs**, batch/mini-batch sizes of **128/16**, **16/8** rollouts and **8,192** response tokens for deep search. Training here uses snippets and Python; the browser-assisted document summarizer is part of the evaluation harness.

<details>
<summary><strong>Paper training data, objective settings and dynamic batching</strong></summary>

The paper starts with 54K Tool-Star and 0.8K STILL examples for SFT in LLaMA-Factory. The RL stage uses 10K Tool-Star examples for reasoning and 1K mixed hard examples from SimpleDeepSearcher and WebSailor for deep search. Reasoning backbones are Qwen2.5-3B/7B-Instruct and Llama3.1-8B-Instruct; deep-search backbones are Qwen3-8B/14B.

Settings under `actor_rollout_ref.actor.crpo` in the [reasoning](scripts/config/crpo_trainer.yaml) and [deep-search](scripts/config/crpo_trainer_dr.yaml) configurations:

| Key | Default | Meaning |
| :--- | ---: | :--- |
| `entropy_deviation_threshold` | `0.3` | Fraction selected by entropy-gap rank; includes ties at the cutoff |
| `temperature` | `1.0` | Contrastive temperature $`\tau`$ |
| `distillation_topk` | `100` | Student-selected vocabulary size |
| `distillation_add_tail` | `true` | Include the omitted mass in KL and entropy |
| `teacher_regularization` | `ema` | Teacher update strategy |
| `teacher_update_rate` | `0.1` | Weight $`\alpha`$ of the new student parameters |
| `combine_grpo` | `false` | Set to `true` for CRPO\* |
| `crpo_weight` | `5.0` | Contrastive weight $`\lambda`$ in CRPO\* only |
| `grpo_weight` | `1.0` | Outcome-level weight in CRPO\* |

Keep `actor.policy_loss.loss_mode=crpo`, `actor.use_kl_loss=False` and `algorithm.use_kl_in_reward=False`. CRPO\* also requires `algorithm.adv_estimator=grpo`. The launchers set these values via YAML and command-line overrides.

Keep each prompt group on one data-parallel rank. Batch and mini-batch prompt counts must be divisible by the data-parallel size, and the batch must contain whole mini-batches. Dynamic batching budgets the longer of the student and teacher contexts for each sample. Allow room for a single full teacher prompt plus its response when setting `ppo_max_token_len_per_gpu`.

</details>

### Resume or export

For faithful resumption, retain the full training checkpoint, including the `extra` files containing the EMA teacher. An older actor-only checkpoint can initialize a new run after export, but cannot restore the teacher's history.

To serve the student, merge the actor shards from a trusted checkpoint. The actor directory contains the Hugging Face configuration and tokenizer. The export does not include the teacher or optimizer.

```bash
python convert_checkpoint_from_verl_to_hf.py merge \
  --backend fsdp \
  --local_dir /path/to/checkpoint/global_step_100/actor \
  --target_dir /path/to/exported-crpo
```

## Evaluation

The [evaluation harness](evaluation) reads `<data_path>/<dataset_name>/test.jsonl`. The paper reports pass@1 with temperature 0.6 and top-p 0.95. Use token F1 for knowledge-intensive QA and the Qwen2.5-72B-Instruct judge for the remaining tasks.

<details>
<summary><strong>1. Install the serving and evaluation environments</strong></summary>

Run from the repository root. Use separate environments for the [vLLM servers](evaluation/vllm_scripts/requirement.txt) and [evaluation driver](evaluation/requirement.txt).

```bash
conda create -n vllm_env python=3.10 -y
conda activate vllm_env
python -m pip install -r evaluation/vllm_scripts/requirement.txt

conda create -n evaluation python=3.10 -y
conda activate evaluation
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r evaluation/requirement.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124
python -m nltk.downloader punkt_tab
```

</details>

<details>
<summary><strong>2. Serve the reasoning and browser models</strong></summary>

Run each service in its own terminal with `conda activate vllm_env`. Adjust GPU IDs, tensor parallelism and context limits for your hardware. The browser endpoint is only needed for document summarization.

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /path/to/exported-crpo \
  --served-model-name crpo --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization 0.75 --port 8002
```

```bash
CUDA_VISIBLE_DEVICES=2,3 vllm serve /path/to/browser-model \
  --served-model-name browser --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization 0.75 --port 8004
```

The paper uses a browser model of the same size as the reasoning backbone. The bundled [server scripts](evaluation/vllm_scripts) contain additional multi-endpoint examples.

</details>

<details>
<summary><strong>3. Generate answers</strong></summary>

Export the same Bright Data variables as for training. Use the actual Conda root and local tokenizer directories. Model names must match the names served above.

```bash
conda activate evaluation
cd evaluation
python infer.py \
  --infer_mode completion_sds \
  --endpoints http://localhost:8002/v1 \
  --default_model crpo --model_path /path/to/exported-crpo \
  --dataset_name gaia hle --data_path data \
  --output_path /path/to/results \
  --prompt_type code_search --turns 1 --counts 1000000 \
  --temperature 0.6 --top_p 0.95 --max_tokens 4096 \
  --max_python_times 5 --max_search_times 10 --sample_timeout 1500 \
  --conda_path /path/to/miniconda3 --conda_env evaluation \
  --summ_model_urls http://localhost:8004/v1 \
  --summ_model_name browser --summ_model_path /path/to/browser-model
```

- `--counts` caps examples per dataset. `--turns 1` generates one attempt; `--turns 1 2 3 4 5` writes five attempts, not five tool calls.
- For Chinese xbench use [infer_cn.py](evaluation/infer_cn.py), `--dataset_name xbench` and `--prompt_type code_search_cn`. For snippet-only reasoning use `--infer_mode completion` and the intended dataset names.
- Outputs go to `<output_path>/<dataset>/<dataset>_output_<turn>.json`. Customize the [English](evaluation/infer_local_sds.sh) or [Chinese](evaluation/infer_local_sds_cn.sh) wrappers before using them.

Retrieval settings affect comparability. The paper specifies US-English search and up to 6,000 tokens per retrieved page. The evaluation harness uses query-language detection and character-based page windows. Check the search locale and browser context limit before comparing results.

</details>

<details>
<summary><strong>4. Score answers</strong></summary>

From `evaluation/`, use `f1` for QA. For example, after generating HotpotQA answers:

```bash
python evaluate.py \
  --output_path /path/to/results/hotpotqa/hotpotqa_output_1.json \
  --task qa
```

For judge scoring, serve Qwen2.5-72B-Instruct and set the endpoint and served name below. The [example judge launcher](evaluation/deploy_qwen2.5_72B_instruct.sh) assumes a GPTQ checkpoint. The `llm_equal` metric credits a match from the equivalence check or the judge.

```bash
python evaluate.py \
  --output_path /path/to/results/gaia/gaia_output_1.json \
  --task qa --use_llm \
  --api_base_url http://localhost:8001/v1 \
  --model_name Qwen2.5-72B-Instruct
```

Use `--task math` for mathematical datasets. The evaluator writes `*_metrics.json` and `*_metrics_overall.json` beside each generation file. After configuring [evaluate.sh](evaluation/evaluate.sh), run `OUTPUT_DIR=/path/to/results bash evaluate_passk.sh` to score individual attempt files. This wrapper does **not** compute an aggregate pass@k.

</details>

## Citation

```bibtex
@article{wu2026crpo,
  title={Contrastive Reinforced Policy Optimization via Privileged Self-Distillation},
  author={Wu, Xingjian and Liu, Junlin and Liu, Xingchen and Zhu, Xuhang and
          Wang, Jianing and Guo, Linsen and Li, Xiaoyu and Cao, Xuezhi and Cai, Xunliang},
  journal={arXiv preprint arXiv:2607.28026},
  year={2026},
  note={Accepted at AAAI 2027},
  url={https://arxiv.org/abs/2607.28026}
}
```

## Acknowledgements

CRPO builds on [verl](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang). The training pipeline follows [ARPO](https://arxiv.org/abs/2507.19849), and the self-distillation formulation builds on OPSD and [SDPO](https://arxiv.org/abs/2601.20802). We thank the contributors to Tool-Star, STILL/CORT, SimpleDeepSearcher, WebSailor, WebThinker, LLaMA-Factory and the evaluation benchmarks.

## License

Code: [Apache 2.0](LICENSE). Models, datasets and external services remain subject to their respective licenses and terms.
