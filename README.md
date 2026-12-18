<div align="center">

# Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models

**Mingyu Cao**<sup>1</sup>, **Lingfei Qian**<sup>2</sup>, **Yan Wang**<sup>2</sup>, **Liang He**<sup>3</sup>, **Da Li**<sup>4</sup>, **Xilu Wang**<sup>1</sup>, **Lu Yin**<sup>5,\*</sup>

<sup>1</sup>University of Surrey &nbsp; <sup>2</sup>Yale University &nbsp; <sup>3</sup>Tongji University &nbsp; <sup>4</sup>University of York &nbsp; <sup>5</sup>Shenzhen University of Advanced Technology

<sup>\*</sup>Corresponding author

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=bm5Bvszv36)
[![OpenReview](https://img.shields.io/badge/OpenReview-bm5Bvszv36-8c1b13.svg)](https://openreview.net/forum?id=bm5Bvszv36)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

---

**TC-APD** replaces the single global confidence threshold of adaptive parallel decoding (APD) with a **per-token threshold** that is calibrated once, offline, from standard-decoding traces. It is **training-free**, adds **no inference-time computation** beyond one table lookup, and plugs into other APD decoders such as SOAR and Dynamic-DLLM.

On LLaDA-8B-Instruct, TC-APD reduces the average number of function evaluations (NFE) from 256 to **68.6** (**×3.73**) at the accuracy of standard decoding (48.0 vs. 47.9 average), and beats a fixed-threshold APD at the same maximum threshold (×2.70).

<p align="center">
  <img src="assets/overview.png" width="760" alt="TC-APD overview">
</p>

<p align="center"><em>At each step every masked position gets a top-1 prediction and a confidence. TC-APD commits a prediction when its confidence clears the threshold of <b>that token</b>, looked up from the calibrated table.</em></p>

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Threshold tables](#threshold-tables)
- [Reproducing the paper](#reproducing-the-paper)
  - [0 · Calibration](#0--calibration-optional)
  - [1 · Main results](#1--main-results-table-1-figure-5)
  - [2 · Calibration-size ablation](#2--calibration-size-ablation-table-3)
  - [3 · Generalization](#3--generalization-table-5-figure-6-table-a16)
  - [4 · Plug-and-play with other APD methods](#4--plug-and-play-with-other-apd-methods-tables-a4a5)
- [Repository layout](#repository-layout)
- [Notes on reproducibility](#notes-on-reproducibility)
- [Citation](#citation)

## How it works

**Offline calibration.** Run standard block-wise decoding (256 steps, block 32) on a calibration set and record, for every intermediate top-1 prediction, its token id $v$, its confidence $c$, and whether it equals the token finally committed at that position. For each token $v$ and grid threshold $\tau$:

- $R_v(\tau)$ is the fraction of predictions of $v$ with $c \ge \tau$ that are final-consistent;
- $A_v(\tau)$ is how many such predictions there are; $N_v$ is the total count of $v$.

The token threshold is the smallest grid value that is still reliable:

$$\tau_v = \min\{\tau : R_v(\tau) \ge \rho,\ A_v(\tau) \ge A_{\min}\},\qquad \text{only if } N_v \ge N_{\min}.$$

We use $\rho = 0.995$, $N_{\min} = 200$, $A_{\min} = 100$ and a grid from 1.00 down to 0.01 in steps of 0.005. Tokens without enough evidence fall back to $\tau_{\text{default}}$.

**Inference.** At each step, a masked position whose top-1 token is $v$ is committed when $c \ge \mathrm{clip}(\tau_v, \tau_{\min}, \tau_{\max})$. If nothing qualifies, the most confident position is committed, so every step makes progress. $\tau_{\max}$ (= $\tau_{\text{default}}$) is the operating point, e.g. *TC-APD (0.90)*.

## Installation

```bash
git clone https://github.com/duterscmy/TC-APD.git
cd TC-APD
conda create -n tcapd python=3.10 -y && conda activate tcapd
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The evaluation is built on [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.8. Download [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) or pass the Hugging Face id directly:

```bash
export MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct     # or a local directory
```

## Quick start

**Evaluate TC-APD on GSM8K** (all scripts accept `LIMIT=N` for a quick smoke test and `DRY_RUN=1` to print commands only):

```bash
LIMIT=20 BENCHMARKS=gsm8k bash scripts/1_main/run.sh standard tc_apd@0.90
```

**Use it in your own code:**

```python
import torch
from transformers import AutoModel, AutoTokenizer
from tc_apd import DecodeConfig, TokenThresholdTable, decode

name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

table = TokenThresholdTable.load("thresholds/llada-8b-instruct/minerva_math_5k.json", default_threshold=0.9)
messages = [{"role": "user", "content": "Natalia sold clips to 48 friends in April, and half as many in May. How many clips did she sell?"}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()

config = DecodeConfig(mode="tc_apd", steps=256, gen_length=256, block_length=32,
                      max_threshold=0.9, default_threshold=0.9, min_threshold=0.01,
                      collect_traces=False)
result = decode(model, input_ids, config, threshold_table=table)
print(tokenizer.decode(result.sequences[0, input_ids.shape[1]:], skip_special_tokens=True))
print("NFE:", result.nfe)
```

`mode` can also be `"standard"` or `"fixed_apd"` (with `confidence_threshold`).

## Threshold tables

Precomputed tables for LLaDA-8B-Instruct are in [`thresholds/llada-8b-instruct/`](thresholds/llada-8b-instruct). Each `.json` maps a token id to its threshold; the matching `.csv` is an audit file with the coverage, precision and status of every observed token.

| File | Calibration data | Traces | Calibrated tokens | Used in |
|---|---|---:|---:|---|
| `minerva_math_5k.json` | Minerva-Math (MATH train) | 5,000 | 1,453 | **all main results** (default) |
| `acecode_5k.json` | ACE-Code | 5,000 | 3,302 | Table 5, Table A1 |
| `gsm8k_5k.json` | GSM8K train | 5,000 | 3,727 | Table A1 |
| `mixed_15k.json` | the three sets above, pooled | 15,000 | 7,397 | Table A2, Figure 6 (3-shot MATH500) |

All tables use $\rho = 0.995$, $N_{\min} = 200$, $A_{\min} = 100$.

## Reproducing the paper

Every experiment is a plain bash script that sources [`scripts/common.sh`](scripts/common.sh). Results go to `outputs/<group>/<benchmark>/<run>/`; a run whose results already exist is skipped, so a script can be resumed. At the end, each script prints a table of accuracy, NFE and speedup through [`tools/summarize.py`](tools/summarize.py).

| Variable | Meaning | Default |
|---|---|---|
| `MODEL_PATH` | LLaDA-8B-Instruct (required) | — |
| `OUT_ROOT` | output root | `outputs` |
| `LAUNCHER` | how Python is started | `accelerate launch --num_processes 1` |
| `BENCHMARKS` | benchmarks to run | depends on the script |
| `LIMIT` | first N examples only | full set |
| `TABLE` | TC-APD threshold table | `minerva_math_5k.json` |
| `DRY_RUN` | `1` prints the commands | `0` |

Generation length 256, 256 steps, block length 32 and greedy decoding are used throughout, unless a section says otherwise. NFE is counted per sample and averaged; **SpeedUp** is NFE(Standard) / NFE(method), and the average SpeedUp is the ratio of the macro-averaged NFEs.

### 0 · Calibration (optional)

The shipped tables are all you need. To rebuild one, or to calibrate a new domain:

```bash
# 1) standard decoding with full per-step logging (GPU; the log is several GB)
bash scripts/0_calibration/collect_traces.sh minerva_math      # or: gsm8k | acecode
# 2) build the table from the log (CPU)
bash scripts/0_calibration/build_table.sh my_table.json outputs/calibration/minerva_math/run.log
```

Several logs can be given to `build_table.sh`; their observations are pooled (this is how `mixed_15k.json` is built).

### 1 · Main results (Table 1, Figure 5)

```bash
bash scripts/1_main/run.sh                         # all methods, GSM8K / MATH500 / HumanEval
bash scripts/1_main/run.sh tc_apd@0.90 standard    # or just some of them
bash scripts/1_main/threshold_sweep.sh             # Fixed APD vs. TC-APD, max threshold 0.70 ... 0.95
```

Methods: `standard`, `fixed_apd@<thr>`, `tc_apd@<thr>`, and the baselines `wino`, `prophet`, `dynamic_dllm`, `osdt`, `learn2pd`. WINO needs a model directory with position-id support; create it once with `bash baselines/wino/prepare_wino_model.sh $MODEL_PATH <dir>` and set `WINO_MODEL_PATH=<dir>`.

<details open>
<summary><b>Table 1</b> — LLaDA-8B-Instruct, Acc / NFE / SpeedUp</summary>

| Method | GSM8K | MATH500 | HumanEval | Average |
|---|---|---|---|---|
| Standard | 72.9 / 256 / ×1.00 | 32.4 / 256 / ×1.00 | 38.4 / 256 / ×1.00 | 47.9 / 256.0 / ×1.00 |
| WINO | 71.3 / 51.1 / ×5.01 | 30.8 / 73.7 / ×3.47 | 35.0 / 61.9 / ×4.14 | 45.7 / 62.2 / ×4.12 |
| Prophet | 74.2 / 111.1 / ×2.30 | 28.6 / 111.8 / ×2.29 | 34.1 / 103.2 / ×2.48 | 45.6 / 108.7 / ×2.36 |
| Fixed APD (0.80) | 73.0 / 60.6 / ×4.22 | 33.2 / 87.8 / ×2.92 | 37.0 / 76.5 / ×3.35 | 47.7 / 74.9 / ×3.42 |
| Fixed APD (0.90) | 72.9 / 77.5 / ×3.30 | 32.4 / 106.0 / ×2.42 | 37.8 / 100.7 / ×2.54 | 47.7 / 94.7 / ×2.70 |
| Dynamic-DLLM | 73.0 / 76.8 / ×3.33 | 32.0 / 105.0 / ×2.43 | 37.2 / 97.5 / ×2.62 | 47.4 / 93.1 / ×2.75 |
| OSDT | 68.6 / 40.8 / ×6.27 | 30.2 / 61.2 / ×4.18 | 27.4 / 61.8 / ×4.14 | 42.1 / 54.6 / ×4.69 |
| Learn2PD | 69.9 / 57.8 / ×4.43 | 33.4 / 88.4 / ×2.90 | 37.8 / 78.8 / ×3.25 | 47.0 / 75.0 / ×3.41 |
| **TC-APD (0.80)** | 72.3 / 53.8 / ×4.76 | 33.2 / 80.7 / ×3.17 | 37.6 / 62.1 / ×4.12 | 47.7 / 65.5 / ×3.91 |
| **TC-APD (0.90)** | 72.1 / 56.4 / ×4.54 | 33.4 / 82.5 / ×3.10 | 38.4 / 66.9 / ×3.83 | **48.0** / 68.6 / ×3.73 |

</details>

Measured throughput (Table 2, tokens/s on one A100): Standard 24.8 / 24.1 / 21.0, Fixed APD (0.90) 85.6 / 60.8 / 56.9, TC-APD (0.90) **108.5 / 73.1 / 82.3** on GSM8K / MATH500 / HumanEval (×4.37 / ×3.03 / ×3.91 over Standard). Each run log contains the per-sample decode time.

### 2 · Calibration-size ablation (Table 3)

How many traces does calibration need? Tables are rebuilt from random subsets of the 5,000 Minerva-Math traces (three independent subsets per size, seeds 2027/2028/2029) and evaluated with TC-APD (0.90).

```bash
bash scripts/0_calibration/collect_traces.sh minerva_math                       # if not done yet
bash scripts/2_calibration_size/build_tables.sh outputs/calibration/minerva_math/run.log
bash scripts/2_calibration_size/run.sh
```

| Traces | GSM8K | MATH500 | HumanEval | Avg. Acc | Avg. NFE |
|---:|---|---|---|---|---|
| 100 | 73.24 ± 0.13 | 31.00 ± 1.25 | 37.20 ± 1.06 | 47.14 ± 0.79 | 71.65 ± 1.16 |
| 200 | 72.88 ± 0.49 | 31.33 ± 0.83 | 35.98 ± 0.61 | 46.73 ± 0.47 | 71.41 ± 1.65 |
| 500 | 73.14 ± 0.91 | 31.33 ± 1.33 | 36.99 ± 0.93 | 47.15 ± 1.00 | 71.24 ± 0.72 |
| 1000 | 72.50 ± 0.63 | 31.87 ± 0.64 | 37.20 ± 1.22 | 47.19 ± 0.39 | 70.07 ± 0.39 |
| 2000 | 72.76 ± 0.18 | 32.00 ± 0.40 | 36.99 ± 1.27 | 47.25 ± 0.57 | 69.75 ± 0.56 |
| 5000 | 73.24 | 32.20 | 37.80 | 47.75 | 69.14 |

Mean ± standard deviation over the three subsets. Even 100 traces give most of the speedup.

### 3 · Generalization (Table 5, Figure 6, Table A16)

A table calibrated once is reused, **without recalibration**, on new domains, a new language, few-shot prompts, other inference settings and other checkpoints.

**Cross-domain and cross-lingual (Table 5).** IFEval, ARC-Challenge, XSum (fixed 500-example subset, built automatically on first use) and MGSM-Chinese, with the chat template:

```bash
bash scripts/3_generalization/cross_domain.sh
```

| Method | IFEval inst / prompt | NFE | ARC-C acc | NFE | XSum R-1 / R-2 | NFE | MGSM-zh EM | NFE |
|---|---|---:|---|---:|---|---:|---|---:|
| Standard | 66.79 / 57.49 | 256 | 84.64 | 256 | 29.95 / 8.80 | 256 | 67.20 | 256 |
| Fixed APD (0.90) | 66.79 / 57.49 | 137.46 | 84.64 | 13.57 | 29.93 / 8.79 | 46.75 | 67.60 | 82.43 |
| TC-APD (ACE-Code table) | 66.55 / 57.30 | 126.57 | 84.39 | **9.76** | 29.83 / 8.96 | 36.14 | 67.60 | 74.94 |
| TC-APD (Minerva-Math table) | 67.03 / 57.86 | **124.62** | 84.56 | 10.12 | 29.88 / 8.98 | **35.81** | 68.00 | **73.63** |

**Few-shot prompts (Figure 6).** The table built from zero-shot traces, applied to 3-shot MATH500 over thresholds 0.75 ... 0.95:

```bash
bash scripts/3_generalization/fewshot_math500.sh
```

**Inference configurations and model variants (Table A16).**

```bash
bash scripts/3_generalization/inference_config.sh            # block 8 | length 512 | chat template
INT8_MODEL_PATH=<gptq-int8-checkpoint> GRPO_MODEL_PATH=<grpo-checkpoint> \
  bash scripts/3_generalization/model_variants.sh            # INT8 GPTQ | GRPO-tuned LLaDA
```

The INT8 run needs `auto-gptq`/`optimum`; prepare the checkpoint once with `python tools/prepare_gptq_checkpoint.py`. As in the paper, the INT8 GSM8K and MATH500 numbers use the first 300 examples.

| Setting | Standard | Fixed APD (0.90) | TC-APD (0.90) |
|---|---|---|---|
| Block length 8 | 46.98 / 256 / ×1.00 | 47.60 / 113.72 / ×2.25 | 47.49 / **92.81** / **×2.76** |
| Generation length 512 | 48.68 / 512 / ×1.00 | 48.65 / 137.79 / ×3.72 | **49.15** / **100.19** / **×5.11** |
| Chat template | 37.26 / 256 / ×1.00 | 37.28 / 86.26 / ×2.97 | **37.97** / **66.15** / **×3.87** |
| INT8 GPTQ | 49.69 / 256 / ×1.00 | 50.67 / 90.76 / ×2.82 | 50.25 / **65.17** / **×3.93** |
| GRPO checkpoint | 55.83 / 256 / ×1.00 | 52.81 / 61.81 / ×4.14 | 51.47 / **45.95** / **×5.57** |

Average accuracy over GSM8K / MATH500 / HumanEval / average NFE / SpeedUp. Per-benchmark numbers are in Table A16 of the paper.

### 4 · Plug-and-play with other APD methods (Tables A4–A5)

TC-APD only changes *which* threshold a prediction is compared against, so it composes with other APD decoders:

- **SOAR + TC-APD:** SOAR's global parallel-decoding threshold is replaced by the token table; its search branch is unchanged.
- **Dynamic-DLLM + TC-APD:** the token threshold is the base and Dynamic-DLLM's online correction is added on top, $\tau_i^t = \tau_{\mathrm{TC}}(\hat x_i^t) + \Delta_i^t$, with $\Delta_i^t = \Delta_i^{t-1} - \alpha(1 - p^{t}_{i,(2)}) + \beta\,(1 - \cos(p_i^t, p_i^{t-1}))$, $\alpha = 0.001$, $\beta = 0.0008$.

```bash
bash scripts/4_plug_and_play/soar.sh
bash scripts/4_plug_and_play/dynamic_dllm.sh
```

| Method | GSM8K | MATH500 | HumanEval | Average |
|---|---|---|---|---|
| SOAR | 73.9 / 71.6 / ×3.58 | 35.0 / 98.7 / ×2.59 | 38.2 / 90.0 / ×2.84 | 49.0 / 86.8 / ×2.95 |
| **SOAR + TC-APD** | 73.4 / 53.6 / ×4.78 | 33.4 / 77.5 / ×3.30 | 39.0 / 62.9 / ×4.07 | 48.6 / **64.7** / **×3.96** |
| Dynamic-DLLM | 73.1 / 76.8 / ×3.33 | 32.0 / 105.0 / ×2.44 | 37.2 / 97.5 / ×2.63 | 47.4 / 93.1 / ×2.75 |
| **Dynamic-DLLM + TC-APD** | 73.3 / 56.8 / ×4.51 | 32.4 / 82.4 / ×3.11 | 37.8 / 66.5 / ×3.85 | **47.8** / **68.6** / **×3.73** |

## Repository layout

```
TC-APD/
├── tc_apd/                      # the method
│   ├── calibration.py           #   trace parsing + token-level threshold search
│   ├── thresholds.py            #   TokenThresholdTable (load / clip / lookup)
│   ├── decoder.py               #   standard, fixed-threshold APD and TC-APD decoding
│   └── integrations/            #   SOAR + TC-APD, Dynamic-DLLM + TC-APD
├── thresholds/llada-8b-instruct/  # precomputed tables (.json) + audit files (.csv)
├── eval_llada.py                # lm-eval-harness model "llada_dist" for every decoder
├── baselines/                   # Prophet, OSDT, WINO, Learn2PD
├── tasks/                       # extra lm-eval tasks (MATH500, calibration sets, XSum-500)
├── tools/                       # table building, result summary, data preparation
└── scripts/
    ├── common.sh
    ├── 0_calibration/           # traces -> threshold table
    ├── 1_main/                  # Table 1, Figure 5
    ├── 2_calibration_size/      # Table 3
    ├── 3_generalization/        # Table 5, Figure 6, Table A16
    └── 4_plug_and_play/         # Tables A4, A5
```

## Notes on reproducibility

- **Hardware.** Results were obtained on NVIDIA A100 GPUs (80 GB; the calibration-size ablation and the generalization and integration experiments on 64 GB A100s) with bf16. NFE does not depend on the hardware; accuracy can differ by a few tenths of a point across GPU types and library versions.
- **Minimum threshold.** The Table 1 TC-APD runs clip thresholds from below at 0.05 on GSM8K and MATH500 and at 0.01 on HumanEval; the later experiments use 0.01. Only one token of the Minerva-Math table lies below 0.05, so the effect is negligible. The scripts follow these settings.
- **Re-implemented parts.** The Dynamic-DLLM + TC-APD decoder (`tc_apd/integrations/dynamic_dllm.py`) and the MGSM-Chinese setup were rewritten for this release from the description in the paper, so their numbers may differ slightly from Tables A5 and 5.
- **Calibration-size tables.** Only the full 5,000-trace table is shipped; the subset tables are rebuilt from your own traces by `scripts/2_calibration_size/build_tables.sh`, so they will not match ours token for token.
- **Model variants.** The INT8 GPTQ and GRPO checkpoints are not distributed here; point `INT8_MODEL_PATH` / `GRPO_MODEL_PATH` at your own copies.
- **Clusters.** `LAUNCHER` can be changed to anything that starts a Python script, e.g. `LAUNCHER="srun python"` inside a Slurm job, or `accelerate launch --num_processes 4` for data-parallel evaluation.

## Citation

```bibtex
@inproceedings{cao2027tcapd,
  title     = {Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models},
  author    = {Cao, Mingyu and Qian, Lingfei and Wang, Yan and He, Liang and Li, Da and Wang, Xilu and Yin, Lu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=bm5Bvszv36}
}
```

## Acknowledgments

This code builds on [LLaDA](https://github.com/ML-GSAI/LLaDA) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). The baselines are adapted from the implementations of [Prophet](https://arxiv.org/abs/2508.19982), [WINO](https://arxiv.org/abs/2507.18578), [SOAR](https://arxiv.org/abs/2602.10953), [Dynamic-DLLM](https://arxiv.org/abs/2606.26120), [OSDT](https://arxiv.org/abs/2511.02077) and [Learn2PD](https://arxiv.org/abs/2509.25188). We thank their authors for releasing their code.

## License

Released under the [Apache 2.0 License](LICENSE). Model weights and datasets are subject to their own licenses.
