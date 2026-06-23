<h1 align="center">CRPO: Contrastive Reinforced Policy Optimization via Privileged Self-Distillation</h1>

<p align="center">
<b>Anonymous Repository for Double-Blind Review</b>
</p>

> [!NOTE]
> This repository contains the **anonymized** codebase, configurations, and evaluation pipeline for **Contrastive Reinforced Policy Optimization (CRPO)**, an agentic reinforcement learning algorithm for training multi-turn, tool-using LLM agents. All author-, institution-, and account-identifying information has been removed to comply with the double-blind review policy, and the repository intentionally contains **no external links**.

---

## 💡 Overview

Post-training of LLMs increasingly relies on two paradigms: **Reinforcement Learning with Verifiable Rewards (RLVR)**, which gives accurate but *sparse* outcome-level rewards, and **On-Policy Self-Distillation (OPSD)**, which gives *dense*, logit-level supervision by letting a single model act as both student and a privileged self-teacher.

In multi-turn **agentic** settings, however, pure OPSD is fragile. Because the self-teacher has access to privileged information (reference solutions, environment feedback), it becomes overconfident exactly where the student is genuinely uncertain — the high-entropy positions that appear right after each tool call. This **exposure bias** causes two failure modes:

1. **Reasoning-route convergence** — the self-teacher blindly follows demonstrated routes, collapsing the entropy at pivotal positions and hurting generalization.
2. **Loss of optimization direction** — uniform KL distillation across all positions yields unstable, unreliable position-level supervision over long horizons.

**CRPO reformulates agentic OPSD from a contrastive-learning perspective** to fix this. The mapping is:

| Contrastive view | CRPO instantiation |
| --- | --- |
| Two views | student context (original) vs. self-teacher context (privileged / augmented) |
| Encoder | the same LLM policy model |
| Representation | per-position output logits |
| Similarity | negative KL divergence between student and (stop-gradient) self-teacher |

### Key ideas

- **Entropy-gap judger.** At every response position, CRPO compares the student's predictive entropy with the self-teacher's. A small gap means the teacher is doing genuine *reflective exploration* (a good distillation target); a large gap means it is merely copying the reference, i.e. *exposure bias*. Ranking the entropy gap **within each rollout group**, the bottom-`p%` positions become **positive pairs** and the rest become **negative pairs**.
- **Group-wise contrastive objective.** Following an InfoNCE-style loss, CRPO *reduces* the KL at positive positions (distilling reflective behavior) while *enlarging* it at negative positions (pushing the student away from exposure-biased predictions). This preserves clear, fine-grained optimization directions instead of blindly imitating the teacher everywhere.
- **Token-level policy gradient with a soft gate.** The CRPO loss is provably equivalent to a contrastively reweighted per-token policy gradient: each position carries a logit-level advantage supplied by the self-teacher, gated by a coefficient whose *sign* sets the direction (toward vs. away from the teacher) and whose *magnitude* comes from softmax-normalized similarities.
- **Stabilized self-teacher.** The self-teacher is kept within a trust region of the policy, implemented efficiently as an **EMA** copy of the student. KL and entropy are computed over a **top-K** vocabulary truncation for efficiency.

### Two variants

- **CRPO** — the contrastive self-distillation loss used as a *standalone* objective (no outcome reward needed). Already surpasses strong agentic-RL baselines, with the gap widening on long-horizon tasks.
- **CRPO\*** — CRPO combined with a GRPO outcome-level objective (`L = L_GRPO + λ · L_CRPO`). Structurally, this keeps the GRPO skeleton intact and only **swaps its regularizer**: the static frozen-reference KL of GRPO is replaced by a dynamic, position-aware contrastive coupling with the self-teacher.

CRPO is evaluated on 13 reasoning and deep-search benchmarks (math, knowledge-intensive QA, GAIA, WebWalkerQA, HLE, xbench-DeepSearch), where it consistently improves training stability and generalization over RLVR and self-distillation baselines.

---

## 📁 Repository Structure

```
CRPO/
├── scripts/                       # Training launch scripts & Hydra configs
│   ├── config/
│   │   ├── crpo_trainer.yaml       # Config for reasoning tasks
│   │   └── crpo_trainer_dr.yaml    # Config for deep-search tasks
│   ├── CRPO_7B_Reasoning_1node.sh
│   ├── CRPO_8B_Deepsearch_1node.sh
│   └── CRPO_14b_Deepsearch_1node.sh
├── verl/                          # RL framework (CRPO algorithm, rollout, tools)
│   └── utils/reward_score/deep_research.py   # Custom reward function
├── evaluation/                    # Evaluation pipeline (inference + metrics)
├── convert_checkpoint_from_verl_to_hf_qwen3.sh   # verl → HF checkpoint conversion
└── requirements.txt
```

The CRPO algorithm itself is implemented on top of the verl framework; the contrastive self-distillation objective and the entropy-gap judger are configured through the `policy_loss` / `crpo` sections of the Hydra config files.

---

## 🏃 Quick Start

Reproducing CRPO involves two stages: **RL training** and **evaluation**. Replace every placeholder (e.g. `<your_path_to_CRPO>`, `<your_model_path>`, `<your_checkpoint_save_dir>`, `<your_API_key>`) with your own values before running.

### 1. Environment Setup

```bash
# Create the conda environment
conda create -n crpo python==3.10
conda activate crpo

# Install torch & flash-attention
pip3 install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip3 install flash-attn --no-build-isolation

# Install the framework dependencies
pip install -r requirements.txt
```

We follow a **cold-start SFT → RL** pipeline to avoid reward collapse in the early RL phase. The cold-start SFT stage is standard supervised fine-tuning and can be run with any LLaMA-Factory-style trainer; this repository focuses on the RL stage.

### 2. Data Preparation

CRPO is trained on two task families:

1. **Reasoning & Knowledge** (`datasets/reasoning/`)
   - `train_10k.parquet`: 10K samples for mathematical and knowledge-intensive reasoning.
   - `valid.parquet`: validation split over standard reasoning/QA benchmarks (AIME, MATH500, GSM8K, HotpotQA, 2Wiki, MuSiQue, Bamboogle, WebWalker, …).

2. **Deep Search** (`rl_datasets/`)
   - `hard_search_1k.parquet`: 1K mixed hard deep-search training samples.
   - `gaia_test.parquet` / `hle_test.parquet`: test sets for GAIA and Humanity's Last Exam (HLE).

Point the `TRAIN_FILES` / `VALID_FILES` variables in the launch scripts to your local copies.

### 3. Search & Browsing API Configuration

CRPO's agents reach the web through two external services. Both are third-party APIs; obtain your own credentials from the respective providers (no links are included here for anonymity).

- **Bright Data — web search.** The search tool issues Bing-style search queries through the **Bright Data** SERP API, a third-party search service that returns structured search results without the deprecation risk of the official Bing API. It is the retriever used during both RL training and evaluation. The tool requires an **API key** and a **zone** name, and is implemented in `verl/workers/agent/tools/search_tool.py` (training) and `evaluation/src/tools/search_tool*.py` (evaluation). Each query returns the top-`max_results` page snippets, which are cached on disk to avoid redundant calls.

- **Jina Reader — web-page extraction (optional, for deep search).** On deep-search tasks the agent must read full pages, not just snippets. The evaluation browsing tool (`evaluation/src/tools/search_tool_sds.py`) can fetch and clean page content via the **Jina Reader** API endpoint (`https://r.jina.ai/<url>`), which is especially helpful for Chinese web pages (e.g. the `xbench` split). Jina is **disabled by default**; enable it and supply a **Jina API key** in `extract_text_from_url(...)`:

  ```python
  # evaluation/src/tools/search_tool_sds.py
  # Default (Jina off):
  self.extract_text_from_url(url, use_jina=False, jina_api_key=None)
  # Enable Jina:
  self.extract_text_from_url(url, use_jina=True, jina_api_key="<your_jina_api_key>")
  ```

The search tool used in RL training is defined in `verl/workers/agent/tools/search_tool.py` (and `verl/workers/rollout/tools/search_tool.py`) and configured via the Hydra config. Provide your Bright Data credentials through the tool params:

<details>
<summary>🔍 Tool configuration (click to expand)</summary>

```yaml
tools:
  call_limit: 6
  max_workers: 64
  timeout: 120
  retry_count: 3
  verbose_logging: true
  fail_on_error: false
  tool_instances:
    python:
      class_path: verl.workers.rollout.tools.python_tool.PythonTool
      params:
        conda_path: /path/to/conda
        conda_env: crpo
    search:
      class_path: verl.workers.agent.tools.search_tool.BingSearchTool
      params:
        api_key: <your_API_key>   # Replace with your search API key
        zone: <your_zone>          # Replace with your search API zone
        max_results: 10
        result_length: 1000
        location: cn
```

</details>

> The search tool keeps a dynamic on-disk cache (`search_cache/search_cache.json`) so repeated queries during training are served without redundant API calls.

### 4. RL Training

Launch scripts for 7B / 8B / 14B backbones live under `scripts/`. Each script exposes all paths and hyper-parameters at the top — edit the placeholders, then run:

```bash
cd scripts/

# Reasoning task (7B, single node)
bash CRPO_7B_Reasoning_1node.sh

# Deep-search task (8B, single node)
bash CRPO_8B_Deepsearch_1node.sh

# Deep-search task (14B, single node)
bash CRPO_14b_Deepsearch_1node.sh
```

**CRPO-specific knobs** (in the `crpo` section of `scripts/config/*.yaml`) map directly to the algorithm:

| Config field | Role in the algorithm |
| --- | --- |
| `policy_loss.loss_mode: crpo` | Enables the contrastive self-distillation objective |
| `temperature` | Temperature `τ` of the InfoNCE-style contrastive loss |
| `distillation_topk` | Top-K vocabulary truncation for KL/entropy (e.g. 100) |
| `distillation_add_tail` | Folds the remaining tail mass into a single aggregated symbol |
| `teacher_regularization: ema` | Keeps the self-teacher in a trust region as an EMA of the student |
| `teacher_update_rate` | EMA update rate of the self-teacher |
| `crpo_weight` | Contrastive weight `λ` (used by CRPO\*) |
| `combine_grpo` | `false` → standalone **CRPO**; `true` → **CRPO\*** (CRPO + GRPO) |
| `grpo_weight`, `grpo_clip_ratio` | GRPO outcome-level terms used only when `combine_grpo: true` |

The reward function is `verl/utils/reward_score/deep_research.py` (`compute_score`), using token-level F1 as the rule-based correctness signal. Tool-output tokens (search snippets, Python outputs) are masked from the loss so that only model-generated tokens are optimized.

### 5. Checkpoint Conversion

Export a trained verl checkpoint to Hugging Face format (edit the `checkpoint_dir` / `BASE_MODEL` / `target_dir` placeholders inside the script first):

```bash
bash convert_checkpoint_from_verl_to_hf_qwen3.sh
```

---

## ✅ Evaluation

The evaluation pipeline uses two conda environments: one for the **vLLM inference service** and one for the **evaluation driver**.

### 1. Launch the vLLM Inference Service

```bash
conda create -n vllm_env python=3.10
conda activate vllm_env
pip install -r requirements.txt
```

Serve the reasoning model (and, for deep search, an optional same-size summarization/browser agent) with vLLM, then point the evaluation script's `infer_endpoints` at the served URLs.

### 2. Set Up the Evaluation Environment

```bash
conda create -n evaluation python=3.10
conda activate evaluation
cd evaluation
pip install -r requirements.txt
```

### 3. Run Inference

Edit the placeholders at the top of `evaluation/infer_local_sds.sh` (or `infer_local_sds_cn.sh` for Chinese datasets):

```bash
EXP_NAME="<your_exp_name>"
MODEL_PATH="<your_model_path>"
OUTPUT_PATH="<your_output_path>"
CONDA_PATH="<your_conda_path>"
CONDA_ENV="<your_env_name>"
BING_API_KEY="<your_search_api_key>"
BING_ZONE="<your_search_api_zone>"
SUMM_MODEL_PATH="<your_summarization_model_path>"
```

Then run:

```bash
bash evaluation/infer_local_sds.sh
```

Following common practice, we report **pass@1** with temperature 0.6 and top-p 0.95; deep-search evaluation additionally enables a browser-equipped search engine.

### 4. Compute Metrics

After inference, score the generations with a strong judge model (e.g. a 72B instruct model). Knowledge-intensive QA uses token-level F1; the remaining tasks use LLM-as-Judge.

```bash
# Start the judge model with vLLM (update the model path inside the script)
bash evaluation/deploy_qwen2.5_72B_instruct.sh

# Set OUTPUT_DIR inside the script, then compute metrics
bash evaluation/evaluate_passk.sh
```

---

## 🤝 Acknowledgements

This implementation builds on the open-source RL-training and inference ecosystem for LLMs (notably the verl training framework and the vLLM / SGLang inference engines). The Python-interpreter tool and the deep-search evaluation harness follow common practices in the tool-integrated reasoning literature. We thank the open-source community for these contributions.

> **Note:** All external links to author/institution-hosted models, datasets, papers, and resources have been intentionally omitted to preserve anonymity during double-blind review. They will be added in the camera-ready release.
