# AXIS-Net

**Adaptive-Exit, Inter-Hemispheric Symmetry Network for Resource-Efficient Alzheimer’s MRI Slice-Level Staging**

[AXIS-Net notebook and training logs](axisnet.ipynb) · [Training script](alzheimer_axis_kaggle.py) · [Dataset](https://huggingface.co/datasets/Falah/Alzheimer_MRI) · [Seed-level results](results.csv) · [Experiment guide](EXPERIMENTS.md)

Can an MRI classifier skip the last stages of EfficientNet-B0 on confident predictions? Across five seeds, AXIS-Net routed **85.3%** of test slices through its first exit on average. Mean accuracy fell by **0.03 percentage points** compared with full-depth inference.

```mermaid
flowchart LR
    A[Axial MRI slice] --> B[EfficientNet-B0 to stride 16]
    B --> C[Symmetry-aware head 1]
    C --> D{Confidence ≥ τ?}
    D -->|Yes| E[Early prediction]
    D -->|No| F[Remaining blocks]
    B -. Features .-> F
    F --> G[Symmetry-aware head 2]
    G --> H[Full-depth prediction]
    C -. Optional probability average .-> H
    style E fill:#a7f3d0,color:#064e3b
    style H fill:#bfdbfe,color:#172554
```

Each head compares projected features with their left-right reflection. Four learned queries pool spatial information, and a zero-initialized output layer adds this signal to the global average pooling classifier. Training starts with the attention contribution at zero.

## Reported results

Official test split · 1,280 slices · seeds 42–46 · mean ± standard deviation from the manuscript

| Inference policy | Accuracy | Macro-F1 | AUROC |
| --- | ---: | ---: | ---: |
| Full depth | 98.58 ± 0.28% | 97.48 ± 0.69% | 0.9984 |
| Adaptive exit | 98.55 ± 0.26% | 97.46 ± 0.73% | — |

In a separate **64-slice CPU benchmark**, mean latency fell from 47.65 to 37.98 ms per slice (20.3%). This run used τ = 0.7 and exited early on 72% of slices. Hardware and the mix of inputs affect latency.

> **Research use only.** The dataset lacks patient identifiers. Similar slices from one person could occur across splits even after duplicate checks. These results measure slice classification and cannot establish diagnostic performance on new patients. Only 15 test slices belong to the Moderate Demented class.

## Train AXIS-Net

Open [axisnet.ipynb](axisnet.ipynb) to inspect the refactored code alongside the original five-seed training logs. To repeat it on Kaggle, enable GPU acceleration and Internet access, then run the AXIS-Net cell. The Python script below contains the same code.

### Local setup

Use 64-bit Python 3.10 or 3.11. Linux is recommended for the CPU profiler, which uses the Unix `resource` module.

```bash
git clone https://github.com/kingknight07/AXIS-Net.git
cd AXIS-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. To download the dataset, audit the splits and train one seed, run

```bash
python alzheimer_axis_kaggle.py --tasks mri --preflight-only --out audit_results
python alzheimer_axis_kaggle.py --tasks mri --mri-models AXIS --seeds 42 --out trial_results
```

See the [experiment guide](EXPERIMENTS.md) for the five-seed run, controls, calibration and reporting guidelines. This repository contains the v5 research pipeline extracted from the study notebook. MRI files and trained checkpoints are excluded.
