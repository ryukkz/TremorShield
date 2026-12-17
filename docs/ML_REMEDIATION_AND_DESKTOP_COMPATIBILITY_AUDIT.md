# TremorShield ML Remediation and Desktop Compatibility Audit

Updated 2026-12-17. This is a task report for the four remediation issues. Experimental runs remain distinct from approved production artifacts. Model approval and provenance statuses remain `UNVERIFIED`.

## Repository baseline and preservation

- Repository: `C:\Users\HP\Downloads\tremorshield (2)\tremorshield`
- Branch / HEAD at start: `integration/ml-adaptive-kalman` / `747464f1b9c3c0b606f60e418259ec56ee7c9586`; upstream matched and the branch was synchronized.
- The worktree already contained modified documentation, Phase 3 usage text, deletions of seven tracked historical feature CSVs, and untracked data, reports, and an earlier ML run. Those files were preserved and not staged as part of this issue.
- `06_ADAPTIVE_KALMAN_FILTER/` and `07_DESKTOP_APPLICATION/` are outside the write boundary. Their file hashes were inventoried before work and must be rechecked before completion.

## Issue 1 — normalized tremor coordinate bounds

**Status: FIXED for the new experimental generation; historical outputs preserved.**

### Finding and root cause

`03_SYNTHETIC_TREMOR_GENERATION/src/injection.py` added a tremor displacement to normalized ground-truth coordinates and left clipping disabled. The historical `data/runs/run_20261216/` output had 510 out-of-range training tremor rows and 160 out-of-range test tremor rows. The extrema were:

| Split | x minimum | x maximum | y minimum | y maximum |
|---|---:|---:|---:|---:|
| Train | -0.0046962 | 1.0031591 | -0.0062640 | 1.0058511 |
| Test | -0.0046899 | 1.0030653 | -0.0061986 | 1.0035077 |

The largest normalized excursion was about 0.006264, or approximately 7.21 pixels at the source screen dimensions. The affected rows came from 34 train participants / 62 trials and 12 test participants / 26 trials. The original audit identified 507 train and all 160 test affected observations inside at least one feature window.

### Correction and measured effect

`src/injection.py` now scales each proposed 2D normalized tremor displacement by one common factor in `[0,1]` chosen to keep both coordinates in the unit square. It preserves displacement direction and attenuates only the portion that would cross a boundary; it neither reflects nor independently clips the coordinate axes. Ground-truth normalized inputs and screen dimensions must be finite and valid. The selected method is recorded as `radial_scale_to_normalized_bounds`.

The new run `03_SYNTHETIC_TREMOR_GENERATION/data/runs/run_20261217_boundary_safe_retry1/` was generated from the same input SHA-256 as the old run (`fd12f6bce777a5ef2b11fb3d6d6f570e733cf9ca0dda37a33c7be29dcd406cdc`) with seed 42 and the same participant/trial split configuration. Results:

| Evidence | Train | Test | Total |
|---|---:|---:|---:|
| Input rows to tremor pipeline | 568,812 | 141,037 | 709,849 |
| Generated rows in combined condition data | 568,812 | 282,074 | 850,886 |
| Rows whose boundary treatment reduced displacement | 510 | 160 | 670 |
| Participants with adjusted rows | 34 | 12 | 46 |
| Affected trials | 62 | 26 | 88 |
| Feature windows containing affected observations | 764 | 307 | 1,071 |
| Affected observation/window pairs | 2,464 | 777 | 3,241 |
| Median realized/requested tremor RMS on affected trials | 0.997341 | 0.997403 | — |
| 5th–95th percentile RMS retention on affected trials | 0.989211–0.999736 | 0.991917–0.999409 | — |

The output validation recorded zero out-of-bounds normalized ground-truth or observed coordinates, and clean observed coordinates equal ground truth exactly. It verified 53/13 participant separation and 465/115 train/test trial separation. The original task labels and the approved four-class mapping were unchanged. Frequency estimates were available for 410 of the 440 tremor trials; all 410 estimated peaks were unchanged after treatment at the FFT-bin resolution of approximately `1 / trial duration`. Thirty trials did not produce a usable estimate. This is evidence against a detected peak shift at that resolution, not proof of zero spectral distortion or a physiological validation of the generated signal.

The Phase 3 pipeline manifest is `03_SYNTHETIC_TREMOR_GENERATION/data/runs/run_20261217_boundary_safe_retry1/pipeline_manifest.json`. It records input/output sizes and hashes, hashes for `run_pipeline.py`, `add_idle_rows.py`, and every `src/*.py`, configuration and configuration hash, participant-set hashes, coordinate/split/frequency validation, Git revision, and the dirty-worktree flag/status entries. The worktree was dirty; the manifest does not claim a clean reproducible checkout. The initial attempted run at `data/runs/run_20261217_boundary_safe/` was interrupted before it produced data; its empty partial idle-fill file was left untouched and is not a valid generation.

### Downstream windows

Windowing completed separately at `05_ML_MODELS/data/windows/window_generation_boundary_safe_20261217/` from the new Phase 3 `train_combined.csv` and `test_combined.csv`. The run used `elapsed_sec`, seconds, 500 ms duration, 100 ms stride, at least 5 events and at least 200 ms observed duration. It produced 104,791 train and 54,542 test windows with the same 46 ordered features and four approved classes; test clean/tremor each have 27,271 windows. Train condition counts are 31,353 clean / 73,438 tremor. The window manifest records the exact input hashes and `windowing.py` SHA-256 `6d51de58790f22927a277fd05f33c8b8876d654752b4cbde09db8b73aed9211d`. This dataset is an experimental candidate, not promoted as canonical.

### Files changed for this issue

- `03_SYNTHETIC_TREMOR_GENERATION/src/injection.py`
- `03_SYNTHETIC_TREMOR_GENERATION/src/config.py`
- `03_SYNTHETIC_TREMOR_GENERATION/src/pipeline.py`
- `03_SYNTHETIC_TREMOR_GENERATION/src/validation.py`
- `03_SYNTHETIC_TREMOR_GENERATION/scripts/run_pipeline.py`
- `03_SYNTHETIC_TREMOR_GENERATION/tests/test_tremor_boundaries.py`
- `03_SYNTHETIC_TREMOR_GENERATION/README.md`
- this report

Focused tests: 3 standard-library `unittest` checks passed for bounds, direction preservation, clean-observation preservation, and peak estimation. The environment does not have `pytest`; no claim is made that pytest tests ran. A final diff check and protected-folder hash verification are pending. No commit has been created yet.

## Issue 2 — Logistic Regression convergence and KNN scaling

**Status: IN PROGRESS.** The historical training code and run record identify Logistic Regression as unscaled with `max_iter=1000`, and KNN as unscaled. A new, separately versioned training run and condition-specific comparison remain to be completed. No old model artifact has been modified.

## Issue 3 — offline feature and desktop compatibility

**Status: IN PROGRESS.** Desktop inspection is read-only. Coordinate, event, timestamp, window, feature, preprocessing, and prediction compatibility findings will be added after source-by-source review. No desktop or Kalman file is authorized for modification.

## Issue 4 — training provenance and condition-specific evidence

**Status: IN PROGRESS.** New-run manifest and prediction evidence work remains. Historical model approval/provenance are still `UNVERIFIED`; no existing artifact is promoted.
