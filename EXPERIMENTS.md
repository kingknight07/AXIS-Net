# Reproducing the MRI study

## Data and audit

The loader fetches [Falah/Alzheimer_MRI](https://huggingface.co/datasets/Falah/Alzheimer_MRI) through Hugging Face Datasets and checks the class order. Review the dataset card before reuse. The study used 5,120 training slices and kept the official 1,280 test slices fixed. Validation targets 15% of the training pool per seed.

| Label | Training pool | Test |
| --- | ---: | ---: |
| Mild Demented | 724 | 172 |
| Moderate Demented | 49 | 15 |
| Non Demented | 2,566 | 634 |
| Very Mild Demented | 1,781 | 459 |

The recorded audit found zero exact duplicates and zero near-duplicate links. Check the preflight report against these counts before comparing runs. Visual clusters cannot substitute for subject IDs.

## Training

The original run used two Tesla T4 GPUs. Allow network access for the dataset and ImageNet weights. Record package versions and hardware with each run. Dependencies are flexible because the original environment lockfile was unavailable.

```bash
python -m pip freeze > environment.txt
python study.py --tasks mri --mri-models AXIS --seeds 42,43,44,45,46 --epochs 40 --patience 10 --val-frac 0.15 --out axis_results
```

Both exits receive class-weighted cross-entropy with label smoothing. The terminal classifier teaches the intermediate exit at temperature 2. Training uses sharpness-aware minimization (ρ = 0.05) and an exponential moving average of weights.

Inspect `axis_results/report.md` and `axis_results/mri/final_AXIS.pt`. The recorded run selected seed 44 by validation performance. The summary covers all five seeds. [results.csv](results.csv) preserves rounded log values in fractional units. The manuscript's dispersion values correspond to population standard deviations across seeds.

## How routing works

1. Compare final probabilities with the average of both exits on validation macro-F1. Keep the final head on ties.
2. Search the threshold grid in ascending order. Accept the first threshold that preserves both validation accuracy and macro-F1. Use 1.01 to disable early exit if none qualifies.
3. Freeze the policy before testing. For actual compute savings, use evaluation mode and batch size one. Batched evaluation computes both heads.

## Controls and contributions

```bash
python study.py --tasks mri --mri-models AXIS,B0-recipe,AXIS-noAttn,AXIS-noSD,AXIS-noSAM --seeds 42,43,44,45,46 --out controls_results
```

These are optional experiments. `AXIS-noSD` removes the intermediate head along with distillation, so it cannot isolate the effect of distillation alone. The script retains earlier SORT and tabular experiment support. Explicitly selecting `--tasks mri` keeps this study on MRI data.

For comparisons, share the command, commit, split counts, seed-level metrics and hardware. Report batch size, thread count and exit rate with latency. Use only trusted local artifacts for baseline comparisons. Run `python smoke_test.py` before submitting a change and exclude scans, private data and credentials from issues and pull requests.
