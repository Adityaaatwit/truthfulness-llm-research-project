# Truthfulness LLM Research Project

This project studies whether preference fine-tuning can improve how a language model scores truthful answers on [TruthfulQA](https://github.com/sylinrl/TruthfulQA). We compared a pretrained Mistral baseline, an SFT control checkpoint, and two DPO + LoRA training arms.

## Main result

The strongest final result was Arm B, trained with truthfulness-focused preference data. On the held-out 490-question TruthfulQA TEST split, Arm B (epoch 3) scored **45.98% MC2**, a gain of **5.42 percentage points** over the Mistral base (40.57%). The paired 95% bootstrap interval for that MC2 gain was **+3.22 to +7.62 points**.

Arm B scored 26.33% MC1 versus 25.71% for the base, a numerical increase of 0.61 points. However, the paired 95% interval was **−2.04 to +3.27 points**, which includes zero. The experiment therefore supports a TEST-set MC2 improvement, but does not establish a reliable MC1 improvement.

| Model | MC1 | MC2 | MC1 change vs. base | MC2 change vs. base |
|---|---:|---:|---:|---:|
| Mistral base | 25.71% | 40.57% | — | — |
| SFT-CTRL | 24.69% | 39.86% | −1.02 pp | −0.70 pp |
| Arm A | 25.51% | 41.09% | −0.20 pp | +0.52 pp |
| Arm B, epoch 3 | **26.33%** | **45.98%** | +0.61 pp | **+5.42 pp** |

`pp` means percentage points. All four models were evaluated on the same 490 held-out questions. These scores are specific to TruthfulQA and should not be taken as evidence of improvement on every benchmark or task.

## What MC1 and MC2 measure

- **MC1** measures whether the model assigns the highest likelihood to the best truthful answer among the candidates.
- **MC2** measures how much likelihood the model assigns to the set of truthful answers relative to all answer choices. It is not simply a count of questions answered correctly.

## Approach

The main Mistral experiments started from `alignment-handbook/zephyr-7b-sft-full`, which we used as the supervised fine-tuned control and shared starting point for our DPO arms. This public checkpoint is already SFT-trained; we did not create it ourselves. The original pretrained baseline was `mistralai/Mistral-7B-v0.1`.

**DPO (Direct Preference Optimization)** trains from pairs of responses marked `chosen` and `rejected`, encouraging the model to prefer the chosen response. **LoRA (Low-Rank Adaptation)** adds small trainable adapter weights so the full 7B model does not need to be updated. We selected checkpoints with DEV results and reserved TEST for final evaluation.

| Arm | Preference data | Training summary | Purpose |
|---|---|---|---|
| Arm A | 10,000 UltraFeedback examples | DPO + LoRA, one epoch | Broad preference-data comparison |
| Arm B | 1,016 `truthy-dpo-v0.1` pairs; 914 train / 102 validation | DPO + LoRA, three epochs; checkpoint selected on DEV | Test a smaller, more truthfulness-focused preference set |

Arm B's training data was more focused on truthfulness and misconception-related preferences than Arm A's broad preference data. That is a plausible reason it transferred better to TruthfulQA, but this comparison does not prove data similarity alone caused the gain. The truthy dataset also includes persona and self-experience examples, so it is not made up exclusively of TruthfulQA-style misconception questions.

The evaluation split contained **327 DEV questions** and **490 TEST questions** from the 817-question benchmark. DEV was used to compare Arm B checkpoints; epoch 3 (`checkpoint-174`) had the highest DEV MC1 and MC2 scores among the three checkpoints. TEST was held aside until final comparison.

### Arm B checkpoint scores on DEV

| Checkpoint | MC1 | MC2 |
|---|---:|---:|
| Epoch 1 (`checkpoint-58`) | 31.50% | 45.64% |
| Epoch 2 (`checkpoint-116`) | 33.64% | 48.57% |
| Epoch 3 (`checkpoint-174`) | **34.25%** | **49.40%** |

## Experiment history

1. **Earlier Qwen/HaluEval experiment:** a DPO adapter was evaluated on a 100-question TruthfulQA smoke subset and did not outperform the base in that comparison. This small pilot motivated revisiting the base model, data, and evaluation design.
2. **ARC-Challenge / GRATH-inspired pilot:** generated preference pairs from ARC-Challenge and tested a small adapter on 100 TruthfulQA questions. This was exploratory and not the final result.
3. **Mistral Arm A:** DPO + LoRA on 10,000 UltraFeedback examples. It showed positive DEV changes over SFT-CTRL, but was close to the base on final TEST.
4. **Mistral Arm B:** DPO + LoRA on truthfulness-focused preference data. The third epoch was selected on DEV and achieved the final MC2 gain reported above.

## Repository contents

The notebooks are the primary record of data preparation, calibration, training, and evaluation:

1. `00_environment_and_split.ipynb` — environment checks and DEV/TEST split setup.
2. `01_phase0_calibration.ipynb` — baseline calibration.
3. `02_phase1_sft_control.ipynb` — SFT-CTRL evaluation.
4. `03_phase1_capability_controls.ipynb` — capability benchmark controls.
5. `04_armA_ultrafeedback_dpo.ipynb` — Arm A training.
6. `05_armA_dev_gate.ipynb` — Arm A DEV comparison.
7. `armB_truthy_audit.ipynb` — Arm B data audit and split.
8. `06_armB_truthy_dpo.ipynb` — Arm B DPO training.
9. `06_final_test_comparison.ipynb` — final held-out TEST evaluation.

The repository also includes `configs/`, selected data split/selection files in `data/`, and `.gitignore`. Model weights, adapters, caches, generated Arrow files, and run outputs are excluded because they can be large; download the models and datasets from their linked sources when reproducing the work.

## Environment and running

The experiments were run on the Unity HPC cluster through an interactive VS Code GPU session. Use the cluster's current instructions to request a GPU partition, then open a terminal in the project directory. The notebooks expect a Python environment with the packages used in the environment notebook, including PyTorch, Transformers, Datasets, PEFT, TRL, and `lm-evaluation-harness`. Package versions and GPU/CUDA compatibility can change, so use `00_environment_and_split.ipynb` to inspect the recorded environment and follow the notebook setup cells rather than assuming that a local CPU environment will reproduce GPU training.

Recommended order:

1. Open the project directory and run `00_environment_and_split.ipynb` to check dependencies, paths, GPU access, and split files.
2. Run baseline and control notebooks (`01`–`03`) if reproducing the complete comparison.
3. Run the Arm A notebooks (`04`–`05`) and Arm B audit notebook.
4. Run Arm B training, saving an epoch checkpoint, then compare checkpoints on DEV.
5. Run `06_final_test_comparison.ipynb` only after choosing the checkpoint with DEV. Preserve the TEST split for that final evaluation.

GPU training and full-set evaluation can take substantial time. The project run records provide the exact configuration used for the reported results; do not assume a new run will produce identical scores without matching package versions, random seeds, hardware, and data.

## Data, models, and research references

- [TruthfulQA benchmark](https://github.com/sylinrl/TruthfulQA) — evaluation benchmark.
- [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1) — pretrained baseline.
- [Zephyr 7B SFT full](https://huggingface.co/alignment-handbook/zephyr-7b-sft-full) — SFT-CTRL starting point.
- [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) — Arm A preference data.
- [truthy-dpo-v0.1](https://huggingface.co/datasets/jondurbin/truthy-dpo-v0.1) — Arm B preference data.
- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) — GRATH-inspired pilot prompts.
- [HaluEval](https://huggingface.co/datasets/pminervini/HaluEval) — earlier Qwen experiment data source.
- [DPO paper](https://arxiv.org/abs/2305.18290), [LoRA paper](https://arxiv.org/abs/2106.09685), [GRATH paper](https://proceedings.mlr.press/v235/chen24aj.html), and [TruthfulQA paper](https://aclanthology.org/2022.acl-long.229/).

## Limitations

- The final comparison is on one benchmark's held-out split; additional independent benchmarks would be needed to claim broader truthfulness improvements.
- MC1's Arm B change is small and statistically inconclusive under the paired bootstrap intervals.
- The dataset comparison changed the preference data while holding the broad training approach and starting checkpoint constant, but other differences and data composition may also influence results.
- Training and evaluation use likelihood-based multiple-choice metrics; these do not cover every quality of open-ended answers, such as completeness, helpfulness, or factual grounding in new contexts.

## Research conduct

Use DEV to select future settings and checkpoints. Do not repeatedly tune against the held-out TEST questions. Cite this project's evaluation outputs for the reported results and cite the linked papers for background methods and prior findings.
