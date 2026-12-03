# patchcore-qc-adversarial-int8-audit

This is an anomaly detection system for quality control on a manufacturing line, built on PatchCore. I tested it three ways: on a held-out test set scored once, under white-box adversarial attacks, and as an INT8 model for an edge CPU. The MVTec AD bottle images stand in for a molded medical device part.

**Verdict: not ready for an unattended line.** On clean test images it ranks every defect above every good part (AUROC 1.000) and catches all 63 defects. It also rejects 4 of 20 good parts at its operating threshold. A perturbation of only 1.3 gray levels (eps 0.005, FGSM or PGD) turns every good part into a reject. Plain random noise of ±3.8 gray levels does the same, with no attacker involved. No attack managed to push a defect below the threshold.

![AUROC, recall and false alarm rate under FGSM, PGD and random noise](results/degradation_curve.png)

## Results

**Clean test** (83 images: 20 good, 63 defect), at the primary threshold frozen on validation:

| Variant | AUROC | Defects caught | Good parts rejected | Precision | F1 | p50 / p95 latency | Size |
|---|---|---|---|---|---|---|---|
| FP32 | 1.000 | 63/63 | 4/20 | 0.940 | 0.969 | 95.24 / 114.00 ms | 32.21 MB |
| INT8 | 1.000 | 63/63 | 3/20 | 0.955 | 0.977 | 84.56 / 98.14 ms | 24.31 MB |

With so few images, exact 95% intervals matter. Recall of 63/63 is [0.943, 1.000], and the FP32 false alarm rate of 4/20 is [0.057, 0.437].

**Attacks on FP32** (L-infinity on 0 to 1 pixels, gray levels out of 255):

| Attack | eps (gray levels) | Two-sided AUROC | Good parts rejected | Defects escaped |
|---|---|---|---|---|
| None | 0 | 1.00 | 4/20 | 0/63 |
| FGSM | 0.005 (1.3) | 0.95 | 20/20 | 0/63 |
| FGSM | 0.05 (12.8) | 0.71 | 20/20 | 0/63 |
| PGD, 10 steps | 0.005 (1.3) | 0.19 | 20/20 | 0/63 |
| PGD, 10 steps | 0.01 (2.6) | 0.00 | 20/20 | 0/63 |
| Random-sign noise | 0.01 (2.6) | 1.00 | 6/20 | 0/63 |
| Random-sign noise | 0.015 (3.8) | 1.00 | 20/20 | 0/63 |

The full grid is in [results/attack.csv](results/attack.csv). The analysis is in [docs/failure_report.md](docs/failure_report.md).

**What I found**

- **The ranking is perfect, but the threshold is weak.** Both variants score AUROC 1.000. The operating threshold, though, is the highest score among only 21 good validation parts, and 4 good test parts scored above it.
- **False alarms are easy to cause and escapes are hard.** A part's score is the highest of its 784 patch distances. Raising it takes one bad patch. Lowering it means every patch has to drop. So attacks flipped every good part at eps 0.005 but never pushed a defect below the threshold.
- **"No escape found" isn't a guarantee.** The closest attacked defect still ended only 0.031 above the threshold (PGD, eps 0.005). The search used only 10 steps and 1 restart, and larger FGSM steps actually raised defect scores, so the escape search gets weaker as eps grows.
- **INT8 speeds up the backbone, not the whole system.** The feature extractor gets about 2× faster (p50 14.45 to 6.74 ms) and about 4× smaller (10.62 to 2.72 MB), with no loss in AUROC or recall. Total latency barely moves, because the nearest-neighbor search over the memory bank takes about 80 ms either way.
- **The threshold choice is a trade.** The alternative F1-optimal threshold had 0 false alarms on clean test, but under attack it would have let up to 4 defects through. The primary threshold traded 4 clean false alarms for 0 escapes. This was checked after the run, and no frozen setting was changed.

<img src="results/misses/pgd001_low1_contamination_003.png" width="49%" alt="Anomaly map of a contamination defect, clean and after PGD at eps 0.01"> <img src="results/misses/fp_good_002.png" width="49%" alt="A good part rejected on clean images, with its anomaly map">

*Left: why escapes are hard. PGD at eps 0.01 spreads a contamination defect's hot spot across the whole part instead of removing it, so the score drops from 1.765 to 1.391 but stays above the 1.279 threshold. Right: why the threshold is weak. This good part was rejected on clean images (score 1.365), and its anomaly map has no compact hot spot, only mild warmth on the inner rim.*

**Recommendation:** run a supervised pilot with a person reviewing every reject. Recalibrate the threshold on real good parts from the line, and pass a natural-shift test suite and a stronger escape search before release. The full mitigation plan is in section 5 of the [failure report](docs/failure_report.md).

## How it works

**Data.** MVTec AD bottle: 209 good training images, plus the official test set of 20 good and 63 defect images (20 broken large, 22 broken small, 21 contamination). The training images are split with seed 42 into fit (188) and val (21). Calib is 50 images drawn from fit for INT8 calibration, and test is the official test folder. Images are resized to 224×224 with no center crop, so defects near the rim stay in frame.

**Model.** PatchCore, written by hand without anomalib. It uses frozen ImageNet ResNet18 features from layer2 and layer3, which gives 384-dim patches on a 28×28 grid. The memory bank is a 10% greedy coreset of the fit patches (14,739 × 384). A part's score is the highest nearest-bank distance over its patches. The score is differentiable with respect to the input, so attacks can use its gradient.

**Threshold.** Set on val only, from 21 good parts and 42 synthetic defects made from them (CutPaste patches and dark blobs). The primary threshold is the highest validation good score, because in medical device QC a missed defect costs more than a false reject. The F1-optimal threshold is reported as the alternative.

<img src="results/synth_grid.png" width="520" alt="Grid of 16 synthetic defects made from validation images, with their scores">

*Synthetic defects made from validation images only. Every one scores far above the 1.279 threshold, which is part of why they look easier to spot than real defects.*

**Attacks.** White-box and two-sided: defects get pushed down (escapes) and good parts get pushed up (false alarms). FGSM runs at seven eps values from 0 to 0.05. PGD (10 steps, step size eps/4, random start, 1 restart) runs at 0.005, 0.01 and 0.02. Random-sign noise is the baseline. Five sanity checks are in [results/sanity.txt](results/sanity.txt). Check 3 (damage grows with eps) failed for FGSM, and the failure report explains why.

**Quantization.** The backbone is exported to ONNX and quantized with ONNX Runtime `quantize_static`: QDQ format, per-channel INT8 weights, and Percentile calibration on the calib split. All 15 convolutions run as integer kernels. The INT8 memory bank and threshold are rebuilt the same way as for FP32.

**Latency.** ONNX Runtime on an Intel Core Ultra 7 155U laptop CPU, which stands in for the edge device. Batch 1, 4 threads, 50 warmup runs and then 1,000 timed runs, covering the feature extractor plus the nearest-neighbor search.

## Keeping the test set clean

1. **Locked in code.** `load_split("test")` raises `PermissionError` unless `allow_test=True` is passed, and only `src/eval.py` passes it.
2. **Hashed splits.** Every image has a SHA-256, and `splits/manifest.json` pins each split file. There are 0 duplicates within or across splits.
3. **Every choice made on val.** That covers the thresholds, the synthetic defects, the attack settings, and the quantization method.
4. **Frozen before the run.** `src/freeze.py` hashes the 11 files that `eval.py` depends on, including the config, the code, both memory banks, and both ONNX models. `eval.py` aborts on any mismatch.
5. **Scored once.** `results/.scored` blocks a second run. The single test run was on 2026-10-26. The 11-item audit in [docs/leakage_audit.md](docs/leakage_audit.md) passes, and it discloses the incidents.
6. **No statistics from the data.** Normalization uses fixed ImageNet constants inside the model.

## Limitations

- **20 good test images.** One false alarm moves the false alarm rate by 5 points.
- **Perfect separation.** AUROC 1.000 makes bootstrap intervals collapse to [1, 1], so the exact intervals above are the ones to trust.
- **Synthetic defects set the threshold.** They look easier to spot than the real defects.
- **Only FP32 was attacked.** The INT8 model was not.
- **Stand-in data and hardware.** MVTec AD is a bottle, not a real device part, and it is licensed for non-commercial use only. Latency comes from a laptop CPU.

## Reproduce it

**Not in this repo:** the MVTec AD images (`data/`), the memory banks (`results/*.npy`), and the ONNX models (`results/*.onnx`). `results/freeze.json` records the SHA-256 of each bank and model, and rebuilding them is deterministic, so a rebuild can be checked against it.

**Setup**

1. Windows and PowerShell, with torch 2.14.1 (CPU), torchvision 0.29.1, onnxruntime 1.31.0 and onnx 1.23.2.
2. Put the MVTec AD bottle category at `data/mvtec/bottle`.

**Run order** (project root, seed 42)

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.data
python -m src.patchcore
python -m src.quantize
python -m src.calibrate
python -m src.bench --notes "plugged in, Zoom closed"
python -m src.attack
python -m src.eval --dry-run
python -m src.freeze
python -m src.eval
jupyter nbconvert --to notebook --execute --inplace report.ipynb
```

| Step | What it does |
|---|---|
| `src.data` | Writes the split files and manifest. Re-runs verify the hashes, and `--force` re-splits identically |
| `src.patchcore` | Builds the FP32 memory bank and smoke-tests it on val |
| `src.quantize` | Exports and quantizes the backbone and builds the INT8 bank (val checks only) |
| `src.calibrate` | Sets the thresholds on val and writes them to `eval_config.yaml` |
| `src.bench` | Measures latency on one val image (about 4 minutes) |
| `src.attack` | Smoke-tests and times the attacks on val |
| `src.eval --dry-run` | Runs eval's exact code path on val and synthetic defects (about 5 minutes) |
| `src.freeze` | Hashes the 11 files `eval.py` depends on |
| `src.eval` | Scores test once (about 12 minutes). It refuses if any hash changed or `results/.scored` exists |
| `report.ipynb` | Builds the report from `results/` and `docs/` only |

## Repo layout

| Path | Role |
|---|---|
| `src/` | Data splits, PatchCore, quantization, calibration, benchmark, attacks, freeze, and eval |
| `eval_config.yaml` | Backbone, coreset ratio, frozen thresholds, eps grid, and PGD settings |
| `splits/` | Split files and the SHA-256 manifest |
| `results/` | Metrics, attack results, tradeoff table, sanity checks, plots, and miss thumbnails |
| `report.ipynb` | The executed report, with tables and figures read from `results/` |
| `docs/curation_log.md` | Dataset source, license, split rationale, and preprocessing choices |
| `docs/leakage_audit.md` | The 11-item audit showing test stayed untouched until the single run |
| `docs/failure_report.md` | Failure modes, root causes, and the mitigation plan |
| `docs/challenges.md` | Corrections made during the build |

## Attribution

The images in `results/` and `report.ipynb` are derived from MVTec AD (Bergmann et al., CVPR 2019 and IJCV 2021) and are shared under CC BY-NC-SA 4.0.

## Context

Built as a course project for CST 620 Computer Vision, Week 7. The scenario, a QC system for a medical device maker, is fictional. A governance memo mapping these results to regulatory obligations was submitted separately and is not included here.
