# CRPO: Contrastive Reinforced Policy Optimization via Privileged Self-Distillation

**Official implementation of the paper accepted at AAAI 2027:** [Contrastive Reinforced Policy Optimization via Privileged Self-Distillation](https://arxiv.org/pdf/2607.28026).

Xingjian Wu<sup>†</sup>, Junlin Liu<sup>†</sup>, Xingchen Liu<sup>†</sup>, Xuhang Zhu<sup>†</sup>, Jianing Wang, Linsen Guo<sup>‡</sup>, Xiaoyu Li, Xuezhi Cao, Xunliang Cai  
**Meituan**  
<sup>†</sup> Equal contribution. <sup>‡</sup> Corresponding author.

[Paper](https://arxiv.org/pdf/2607.28026) · [Method](#method) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

## Introduction

CRPO trains multi-turn, tool-using language models through contrastive self-distillation. A student solves a task using its ordinary context, while a self-teacher receives privileged feedback from successful rollouts and tool interactions. Instead of imitating the teacher at every position, CRPO ranks the student–teacher entropy gap within each prompt's rollout group and contrasts positive and negative positions. This supplies dense supervision while reducing imitation of predictions dominated by privileged information.

The paper evaluates CRPO and its reward-augmented variant, **CRPO\***, on mathematical reasoning, knowledge-intensive QA, and deep-search benchmarks, including AIME, MATH, GSM8K, HotpotQA, GAIA, WebWalkerQA, HLE, and xbench-DeepSearch. The implementation builds on [verl](https://github.com/volcengine/verl).

<div align="center">
  <img src="docs/overview.png" alt="CRPO pipeline: grouped student rollouts, privileged self-teacher feedback, entropy-gap partitioning, and contrastive optimization with optional GRPO." width="100%">
</div>

## Method

For a prompt $x$, sample $G$ rollouts. At a model-generated position $(i,t)$, the student sees $S_{i,t}=(x,y_{i,<t})$ and the teacher sees $T_{i,t}=(x,f_i,y_{i,<t})$, where $f_i$ contains privileged feedback. Tool outputs remain part of the context but are excluded from the optimization mask.

### Student top-K distributions and detached teacher

Write $s=\pi_\theta(\cdot\mid S_{i,t})$ and $q=\operatorname{sg}(\pi_{\theta'}(\cdot\mid T_{i,t}))$, where $\operatorname{sg}$ stops the teacher gradient. Select $\mathcal V_K=\operatorname{TopK}(s)$ **from the student**, then evaluate both distributions on this same support. Preserve the original probabilities and aggregate all omitted vocabulary mass into one tail symbol:

$$
s_{\mathrm{tail}}=1-\sum_{v\in\mathcal V_K}s_v,
\qquad q_{\mathrm{tail}}=1-\sum_{v\in\mathcal V_K}q_v.
$$

The reverse KL and entropy approximations include that tail:

$$
\widehat{\mathrm{KL}}_K(s\Vert q)
=\sum_{v\in\mathcal V_K}s_v\log\frac{s_v}{q_v}
+s_{\mathrm{tail}}\log\frac{s_{\mathrm{tail}}}{q_{\mathrm{tail}}},
$$

$$
\widehat H_K(r)=-\sum_{v\in\mathcal V_K}r_v\log r_v-r_{\mathrm{tail}}\log r_{\mathrm{tail}},
\qquad r\in\{s,q\}.
$$

This is a coarsened $K+1$-symbol distribution, rather than a renormalization of the top-K probabilities alone. The paper uses $K=100$.

### Entropy-gap selection and group contrast

Let $\mathcal M_x$ contain all eligible model-generated positions across the rollouts **for the same prompt**. Rank the signed gap $\Delta_{i,t}=\widehat H_K(s)-\widehat H_K(q)$ within $\mathcal M_x$. The bottom $p$ fraction forms $\mathcal P_x$; the remaining positions form $\mathcal N_x$. Selection is detached from the gradient. A small gap is the paper's proxy for reflective exploration; a large gap indicates possible exposure bias.

With $\operatorname{sim}_{i,t}=-\widehat{\mathrm{KL}}_K(s\Vert q)$, the per-prompt objective is

$$
\mathcal L_{\mathrm{CRPO}}(x)
=-\log\frac{\sum_{(i,t)\in\mathcal P_x}\exp(\operatorname{sim}_{i,t}/\tau)}
{\sum_{(i,t)\in\mathcal M_x}\exp(\operatorname{sim}_{i,t}/\tau)}.
$$

Training averages the group objectives. Minimization pulls positive positions toward the teacher and pushes negative positions away. The numerator is a sum, with no additional division by the number of positive positions. The paper uses $p=0.3$ and $\tau=1.0$.

### CRPO, CRPO*, and the EMA teacher

**CRPO** uses the contrastive objective alone. **CRPO\*** adds the clipped, outcome-level GRPO objective, with its frozen-reference KL coefficient set to zero:

$$
\mathcal L_{\mathrm{CRPO}^{*}}
=\mathcal L_{\mathrm{GRPO},\,\beta=0}+\lambda\mathcal L_{\mathrm{CRPO}},
\qquad \lambda=5.
$$

Standalone CRPO omits the outcome-level policy-gradient term. The provided training pipeline still uses reference answers and verifier feedback to construct privileged teacher contexts. Demonstrations require explicit verified-success metadata; a positive reward or partial answer F1 alone does not establish a successful solution.

The implementation maintains a teacher initialized from the student and updates its parameters by

$$
\theta'\leftarrow(1-\alpha)\theta'+\alpha\theta,
\qquad \alpha=0.1.
$$

EMA is a **parameter-space surrogate** for stabilizing the teacher. It is not the exact distribution-space trust-region solution derived in the appendix, $q^*\propto\pi_{\theta_{\mathrm{ref}}}^{1-\alpha}\pi_\theta^{\alpha}$. Teacher predictions are detached during student optimization.

## Repository structure

```text
CRPO/
├── scripts/
│   ├── config/crpo_trainer.yaml       # Reasoning configuration
│   ├── config/crpo_trainer_dr.yaml    # Deep-search configuration
│   ├── CRPO_7B_Reasoning_1node.sh
│   ├── CRPO_8B_Deepsearch_1node.sh
│   └── CRPO_14b_Deepsearch_1node.sh
├── verl/
│   ├── trainer/ppo/core_algos.py      # CRPO and GRPO objectives
│   ├── workers/actor/dp_actor.py      # Student/teacher optimization
│   ├── workers/agent/tools/          # Search and Python tools
│   └── utils/reward_score/deep_research.py
├── evaluation/
│   ├── data/                         # Benchmark JSONL inputs
│   ├── infer.py                      # English inference driver
│   ├── infer_cn.py                   # Chinese inference driver
│   ├── evaluate.py                   # Rule-based and judge metrics
│   └── vllm_scripts/                 # Model-serving examples
├── docs/overview.png                 # Overview from the paper
├── convert_checkpoint_from_verl_to_hf.py
└── requirements.txt
```

## Setup

Use Linux with NVIDIA GPUs, a CUDA-compatible PyTorch installation, and Conda. The supplied launchers target one node with 4 GPUs for 7B reasoning or 8 GPUs for deep search; the paper's experiments use 16 NVIDIA H800 GPUs. Memory requirements depend on model size, sequence lengths, and rollout budget.

From the repository root:

```bash
conda create -n crpo python=3.10 -y
conda activate crpo
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install vllm==0.8.4 transformers==4.51.3 langid requests
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Install a CUDA toolkit/compiler compatible with PyTorch when building FlashAttention. The root requirements file does not install vLLM, so it is installed explicitly above. The repository also provides separate evaluation dependency snapshots below.

For bundled verl CPU checks, the verification environment uses Python 3.11, PyTorch 2.6.0, NumPy 2.2.6, Transformers 4.51.3, and `setuptools<81`. Install `numpy==2.2.6` in that environment (`python -m pip install numpy==2.2.6`): NumPy 2.4.6 removed the `np.reshape(newshape=...)` argument used by the existing `verl.protocol.fold_batch_dim` implementation. This dependency note concerns CPU checks; CUDA training has not been validated.

### Models and data

Provide a local Hugging Face model directory, including tokenizer files. The paper uses Qwen2.5-3B/7B-Instruct and Llama3.1-8B-Instruct for reasoning, and Qwen3-8B/14B for deep search. **Trained CRPO checkpoints and the training Parquet files are not bundled in this repository.** Paths in launchers are examples to replace with your own files.

The paper follows a cold-start SFT → RL pipeline. SFT uses Tool-Star's 54K examples plus 0.8K STILL examples with LLaMA-Factory; this repository's CRPO launchers start at the RL stage. Use a suitable SFT checkpoint to reproduce that pipeline. The RL data comprises 10K Tool-Star examples for reasoning and 1K mixed hard examples from SimpleDeepSearcher and WebSailor for deep search; the repository does not provide a script that reconstructs these exact mixtures.

Training and validation files must follow the [verl Parquet dataset format](verl/utils/dataset/README.md), with a chat-message `prompt`, a `data_source`, and `reward_model.ground_truth` containing the reference answer or answers. Configure `TRAIN_FILES` and `VALID_FILES` in the chosen launcher. The reward function in [deep_research.py](verl/utils/reward_score/deep_research.py) uses answer F1, format checks, and a multi-tool bonus; the prompts and responses must follow its tool tags and `\boxed{...}` answer format.

Evaluation inputs are included under [evaluation/data](evaluation/data). Preserve the benchmark splits and their upstream terms when preparing additional data. Each dataset is read from `<data_path>/<dataset_name>/test.jsonl`.

### Search and Python services

The included `BingSearchTool` sends Bing search requests through the [Bright Data SERP API](https://brightdata.com/products/serp-api). Supply an API key and a configured SERP zone; the legacy `bing_*` evaluation arguments refer to these Bright Data credentials.

```bash
export BRIGHTDATA_API_KEY="your-api-key"
export BRIGHTDATA_ZONE="your-serp-zone"
```

In the chosen YAML file, configure `actor_rollout_ref.rollout.tools.tool_instances`. The Python tool needs the Conda installation directory and environment name; it executes `<conda_path>/envs/<conda_env>/bin/python`. Search requires network access and a writable cache location. Use `location: us` for the paper's US search setting; the search implementation also selects English or Chinese query parameters based on detected query language.

Deep-search **evaluation** additionally needs an OpenAI-compatible browser/summarization model endpoint and network access to retrieved pages. The paper uses a browser agent of the same size as the reasoning model. [Jina Reader](https://jina.ai/reader/) extraction is optional and disabled by default in [search_tool_sds.py](evaluation/src/tools/search_tool_sds.py); it is not required for the commands below. The supplied training launchers configure snippet search and Python tools.

## Training

Edit the selected launcher before running: set `CONFIG_PATH`, `ACTOR_MODEL_PATH`, `TRAIN_FILES`, `VALID_FILES`, `SAVE_PATH`, GPU visibility, and logging settings. Set the Python tool environment in its YAML. For offline Weights & Biases logging, use `WANDB_MODE=offline` and leave any launcher `WANDB_API_KEY` empty; otherwise configure your account.

```bash
conda activate crpo
bash scripts/CRPO_7B_Reasoning_1node.sh
# Or choose a deep-search launcher:
bash scripts/CRPO_8B_Deepsearch_1node.sh
bash scripts/CRPO_14b_Deepsearch_1node.sh
```

Run one launcher for the intended experiment. These are configurable single-node examples. In the supplied deep-search scripts, 8B uses a response limit of 10,000 tokens, while 14B uses 6,192 tokens, a batch size of 64, a mini-batch size of 8, and 12 rollouts with 6 initial samples. The paper specifies 8,192 response tokens, batch size 128, mini-batch size 16, and 16 rollouts with 8 initial samples for deep search, with 16 H800 GPUs. Adjust the launcher and distributed environment to match the experiment you intend to reproduce.

The algorithm settings are under `actor_rollout_ref.actor` in [crpo_trainer.yaml](scripts/config/crpo_trainer.yaml) and [crpo_trainer_dr.yaml](scripts/config/crpo_trainer_dr.yaml):

| Configuration | Paper setting | Meaning |
| --- | --- | --- |
| `policy_loss.loss_mode` | `crpo` | Select the CRPO objective |
| `crpo.entropy_deviation_threshold` | `0.3` | Bottom fraction of entropy gaps selected as positives; not an absolute gap threshold |
| `crpo.temperature` | `1.0` | Contrastive temperature $\tau$ |
| `crpo.full_logit_distillation` | `true` | Use distribution-level student/teacher supervision |
| `crpo.distillation_topk` | `100` | Student-selected vocabulary support |
| `crpo.distillation_add_tail` | `true` | Include the remaining mass in both KL and entropy |
| `crpo.teacher_regularization` | `ema` | Maintain an EMA teacher |
| `crpo.teacher_update_rate` | `0.1` | Student weight in the EMA update |
| `crpo.combine_grpo` | `false` / `true` | CRPO / CRPO\* |
| `crpo.crpo_weight` | `5.0` | Contrastive weight $\lambda$ in CRPO\* |
| `crpo.grpo_weight` | `1.0` | Outcome-level objective weight in CRPO\* |

The launchers select standalone CRPO by default. Set `COMBINE_GRPO=True` in the chosen launcher for CRPO\*. It maps to the Hydra override `actor_rollout_ref.actor.crpo.combine_grpo=true`; retain `actor_rollout_ref.actor.use_kl_loss=False` and `algorithm.kl_ctrl.kl_coef=0.0` to disable frozen-reference KL. The `self_distillation` section controls successful-demonstration selection and environment-feedback prompts.

### Export a checkpoint

To resume CRPO training faithfully, retain the complete training checkpoint, including `extra` state: it stores the sharded EMA teacher alongside the actor's training state. Older CRPO checkpoints without EMA teacher state cannot restore that teacher and are rejected for EMA resumption. You can instead export their actor and use it to initialize a new training run with a newly initialized teacher.

Merge an FSDP actor checkpoint into a Hugging Face model directory before serving it. This exports the inference model, not the EMA state needed to resume training. Replace the paths with your checkpoint, its original model/tokenizer directory, and the desired export directory:

```bash
python convert_checkpoint_from_verl_to_hf.py merge \
  --backend fsdp \
  --local_dir /path/to/checkpoint/global_step_100/actor \
  --hf_model_path /path/to/original-model \
  --target_dir /path/to/exported-crpo
```

[convert_checkpoint_from_verl_to_hf_qwen3.sh](convert_checkpoint_from_verl_to_hf_qwen3.sh) provides batch-conversion examples; customize its model paths and checkpoint step lists before use.

## Evaluation

### Install the serving and evaluation environments

Run these installation commands from the repository root. The driver and serving processes have separate dependency snapshots:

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
```

The dependency filenames are **`requirement.txt`** in both evaluation directories. The inference entrypoint downloads NLTK's `punkt` resource on startup, so make it available in the evaluation environment.

### Serve the models

Start each service in its own terminal with `vllm_env` active, adjusting GPU assignments and tensor parallelism to your hardware. The following examples use four GPUs for a reasoning model and a browser model:

```bash
conda activate vllm_env
CUDA_VISIBLE_DEVICES=0,1 vllm serve /path/to/exported-crpo \
  --served-model-name crpo --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization 0.75 --port 8002
```

```bash
conda activate vllm_env
CUDA_VISIBLE_DEVICES=2,3 vllm serve /path/to/browser-model \
  --served-model-name browser --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization 0.75 --port 8004
```

The model name passed to the driver must match `--served-model-name`; its tokenizer path must correspond to that model. Additional multi-endpoint examples are in [evaluation/vllm_scripts](evaluation/vllm_scripts).

### Generate answers

From the repository root, activate the evaluation environment and enter `evaluation/`. Replace the model, Conda, and output paths below. The search credentials exported earlier must be available in this shell.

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
  --bing_api_key "$BRIGHTDATA_API_KEY" --bing_zone "$BRIGHTDATA_ZONE" \
  --summ_model_urls http://localhost:8004/v1 \
  --summ_model_name browser --summ_model_path /path/to/browser-model
```

`--counts` caps examples per dataset; the driver processes the smaller of this cap and the dataset size. `--turns 1` generates one attempt per question for pass@1; `--turns 1 2 3 4 5` writes five separate attempts. These are sampling runs, not tool-call limits. Outputs are saved as `<output_path>/<dataset>/<dataset>_output_<turn>.json`.

For Chinese xbench evaluation, use `infer_cn.py`, `--dataset_name xbench`, and `--prompt_type code_search_cn`. For snippet-only reasoning, use `--infer_mode completion` and select the relevant reasoning dataset names. The editable wrappers [infer_local_sds.sh](evaluation/infer_local_sds.sh) and [infer_local_sds_cn.sh](evaluation/infer_local_sds_cn.sh) expose the same configuration; their default sample cap and multiple sampling runs differ from the single-attempt example above.

### Score answers

The paper reports token-level F1 for knowledge-intensive QA and Qwen2.5-72B-Instruct judge accuracy for the remaining tasks. For F1, run the evaluator without `--use_llm`:

```bash
# From evaluation/, after generating HotpotQA answers:
python evaluate.py \
  --output_path /path/to/results/hotpotqa/hotpotqa_output_1.json \
  --task qa
```

For judge scoring, serve your Qwen2.5-72B-Instruct checkpoint on available GPUs. The supplied [deploy_qwen2.5_72B_instruct.sh](evaluation/deploy_qwen2.5_72B_instruct.sh) uses four GPUs, port 8001, and `--quantization gptq`; it requires a compatible GPTQ checkpoint. Remove that option and adjust GPU resources if serving unquantized weights. Then run:

```bash
# From evaluation/:
python evaluate.py \
  --output_path /path/to/results/gaia/gaia_output_1.json \
  --task qa --use_llm \
  --api_base_url http://localhost:8001/v1 \
  --model_name Qwen2.5-72B-Instruct
```

Use `--task math` for mathematical datasets. Each evaluation writes `*_metrics.json` and `*_metrics_overall.json` beside the generation file. [evaluate_passk.sh](evaluation/evaluate_passk.sh) loops over generation files after you set `OUTPUT_DIR`; run it from `evaluation/` and configure the judge in [evaluate.sh](evaluation/evaluate.sh). This wrapper scores attempts individually and does not aggregate pass@k across attempts. Its default enables the judge for every dataset, so use the direct F1 command above when reproducing the paper's knowledge-QA metric.

## Citation

The arXiv preprint is dated **2026**; the conference acceptance is **AAAI 2027**.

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

We thank the contributors to [verl](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and [SGLang](https://github.com/sgl-project/sglang). The paper's training pipeline follows [ARPO](https://arxiv.org/abs/2507.19849), and the self-distillation formulation builds on OPSD and [SDPO](https://arxiv.org/abs/2601.20802). We also acknowledge Tool-Star, STILL/CORT, SimpleDeepSearcher, WebSailor, WebThinker, LLaMA-Factory, and the benchmark authors for the data, tools, and evaluation protocols used in this work.

## License

The code is distributed under the [Apache License 2.0](LICENSE). Existing upstream copyright and license notices are retained. Models, datasets, and external services remain subject to their respective licenses and terms.
