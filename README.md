<div align="center">

# Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models

[**Mingyu Cao**](https://duterscmy.github.io/)<sup>1,\*</sup>, [**Liang He**](https://scholar.google.com/citations?user=x9IV88MAAAAJ)<sup>2,\*</sup>, [**Lingfei Qian**](https://scholar.google.com/citations?user=EYKXSgUAAAAJ)<sup>3</sup>, [**Yan Wang**](https://medicine.yale.edu/profile/yan-wang-yw937/)<sup>3</sup>, [**Da Li**](https://dali-dl.github.io/)<sup>4</sup>, [**Xilu Wang**](https://scholar.google.com/citations?user=Xmlr1xQAAAAJ)<sup>1</sup>, [**Lu Yin**](https://luuyin.com/)<sup>5,✉</sup>

<sup>1</sup>University of Surrey &nbsp; <sup>2</sup>Tongji University &nbsp; <sup>3</sup>Yale University &nbsp; <sup>4</sup>University of York &nbsp; <sup>5</sup>Shenzhen University of Advanced Technology &nbsp; <sup>\*</sup>Equal contribution &nbsp; <sup>✉</sup>Corresponding author

<img src="assets/affiliations.png" width="70%" alt="Yale University, University of Surrey, Tongji University, University of York, Shenzhen University of Advanced Technology">

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=bm5Bvszv36)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://duterscmy.github.io/tc-apd-introduction)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

**TC-APD** replaces the single global confidence threshold of adaptive parallel decoding with a **per-token threshold**, calibrated once offline from standard-decoding traces. It is training-free, costs one table lookup at inference, and plugs into other parallel decoders such as SOAR and Dynamic-DLLM.

<p align="center"><img src="assets/overview.png" width="75%" alt="TC-APD overview"></p>

At each step, a masked position whose top-1 prediction is token $v$ is committed when its confidence reaches $\tau_v$, the smallest threshold at which predictions of $v$ were final-consistent at least 99.5% of the time during calibration. Tokens without enough calibration evidence use a default threshold.

## Main Results on LLaDA

<p align="center"><img src="assets/table1.png" width="85%" alt="Main results on LLaDA-8B-Instruct"></p>

At the same maximum threshold, TC-APD outperforms fixed-threshold APD: at 0.90 it lowers the average NFE from 94.7 to 68.6 (×2.70 → ×3.73 speedup) while matching the accuracy of standard decoding (48.0 vs. 47.9).

<p align="center"><img src="assets/decoding_path.png" width="85%" alt="Decoding path of fixed-threshold APD vs. TC-APD on one example"></p>

Decoding paths of one block of the same example (each cell is a token committed at a given step). Fixed-threshold APD is held back by a few low-confidence tokens and needs 18 steps; TC-APD finishes the block in 8 steps (−56%).

## Installation

```bash
git clone https://github.com/duterscmy/TC-APD.git && cd TC-APD
conda create -n tcapd python=3.10 -y && conda activate tcapd
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir models/LLaDA-8B-Instruct
export MODEL_PATH=$PWD/models/LLaDA-8B-Instruct
```

## Quick start

```python
from tc_apd import DecodeConfig, TokenThresholdTable, decode

table = TokenThresholdTable.load("thresholds/llada-8b-instruct/minerva_math_5k.json", default_threshold=0.9)
config = DecodeConfig(mode="tc_apd", gen_length=256, steps=256, block_length=32,
                      max_threshold=0.9, default_threshold=0.9, min_threshold=0.01, collect_traces=False)
result = decode(model, input_ids, config, threshold_table=table)   # model / input_ids: LLaDA as usual
print(result.nfe)
```

## Reproducing the paper

One script per experiment. Each script runs its whole pipeline, skips runs that are already finished, and prints a table of accuracy, NFE and speedup at the end. The header of each script documents its settings.

| Script | Reproduces |
|---|---|
| `scripts/1_main.sh` | Table 1 (all baselines), Table 2, Figure 5 |
| `scripts/2_calibration_size.sh` | Table 3 |
| `scripts/3_generalization.sh` | Table 5, Figure 6, Table A16 |
| `scripts/4_plug_and_play.sh` | Tables A4, A5 (SOAR / Dynamic-DLLM + TC-APD) |
| `scripts/run_all.sh` | all of the above |
| `scripts/0_calibration.sh` | rebuild a threshold table (optional) |

Useful variables: `OUT_ROOT` (default `outputs`), `BENCHMARKS`, `LIMIT` (first N examples), `DRY_RUN=1` (print the commands only), and `LAUNCHER` (default `accelerate launch --num_processes 1`; e.g. `srun python` on Slurm).

**Threshold tables.** `thresholds/llada-8b-instruct/` holds the calibrated tables: Minerva-Math (the default, used for all main results), GSM8K, ACE-Code, and the three pooled. Each table is a `.json` that maps a token id to its threshold, with an audit `.csv` next to it.

## Citation

```bibtex
@inproceedings{cao2027tcapd,
  title     = {Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models},
  author    = {Cao, Mingyu and He, Liang and Qian, Lingfei and Wang, Yan and Li, Da and Wang, Xilu and Yin, Lu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgments

Built on [LLaDA](https://github.com/ML-GSAI/LLaDA) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). The baselines are adapted from [Prophet](https://arxiv.org/abs/2508.19982), [WINO](https://arxiv.org/abs/2507.18578), [SOAR](https://arxiv.org/abs/2602.10953), [Dynamic-DLLM](https://arxiv.org/abs/2606.26120), [OSDT](https://arxiv.org/abs/2511.02077) and [Learn2PD](https://arxiv.org/abs/2509.25188). Released under the [Apache 2.0 License](LICENSE).
