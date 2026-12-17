# Part 5 – Cost, Reproducibility and Integration

## Overview

This part answers the CTO's practical questions with measurements on our own GPU: how long one image takes, how many network evaluations it needs, what it costs at each client's volume, and whether the same request always gives the same image. It also merges every part into the single `code.ipynb` required by the brief.

All code is in section 5 of `code.ipynb`. Results are written to `results/` when the notebook runs.

## What is in section 5

| Section | Content |
|---|---|
| 5.1 | Versions, GPU and seed for the first cell; determinism settings check |
| 5.2 | Loads the trained model and prints a SHA-256 fingerprint of its weights |
| 5.3 | `p5_sample`: the Part 3 DDPM/DDIM equations, extended with per-request seeds and optional fp16; numerical check that it gives the same images as Part 3 |
| 5.4 | Timing of every configuration at batch sizes 1, 16, 64, 256 (warm-up, `torch.cuda.synchronize()`, median of repeats); linear fit time vs NFE |
| 5.5 | Cost model per client: GPUs needed, worst-case wait (batch fill + generation), cost per day and per 1,000 images; Doodle cost for every sampler |
| 5.6 | Seven reproducibility tests (pass/fail) and a saved reference for "days later" |
| 5.7 | The summary table required by the brief (quality/diversity columns filled from Part 4) |
| 5.8 | Integration checklist |

## Configurations compared

DDPM 1000 steps (stochastic), DDIM 250 / 100 / 50 / 20 / 10 steps (deterministic), and DDIM 10 steps in half precision (fp16).

## Assumptions (all in one dictionary in 5.5, easy to change)

| Assumption | Value | Why |
|---|---|---|
| GPU price | $0.35 per T4-hour | typical on-demand cloud price; check the current price list |
| Utilisation | 60% | serving GPUs are never busy 100% of the time |
| Doodle peak | 3× average traffic | GPUs must be sized for the busiest hour |
| Northlight volume | 500 images / week, paid per GPU-hour | "a few hundred per week", batch jobs |
| Atelier volume | 10,000 images / day, peak 2× | our estimate of "moderate" |

## Results on the T4 (Colab run of 17 Dec 2026)

These numbers come from our own Colab T4 run. Rerunning the notebook gives the same costs to within a few percent, because GPU timings vary slightly between runs.

### Time per image

| Configuration | NFE | One image alone (batch 1) | Per image at the fastest batch (64) |
|---|---:|---:|---:|
| DDPM-1000 (stochastic) | 1000 | 3.89 s | 0.353 s |
| DDIM-250 | 250 | 0.98 s | 0.092 s |
| DDIM-100 | 100 | 0.40 s | 0.036 s |
| DDIM-50 | 50 | 0.27 s | 0.018 s |
| DDIM-20 | 20 | 0.084 s | 0.0073 s |
| DDIM-10 | 10 | 0.042 s | 0.0037 s |
| DDIM-10 fp16 | 10 | 0.070 s | 0.0029 s (batch 256) |

- Time is proportional to the number of network evaluations: at batch 1, time = 23 ms + 3.86 ms × NFE (R² = 0.9997). Any step count can therefore be priced from one number.
- Batching gives about 11× more images per second (batch 1 to 64). Batch 256 was *slower* per image than batch 64 on every fp32 configuration, so the cost model always uses the fastest measured batch.
- Half precision (fp16) only helps at batch 256 (about 2× faster). At batch 1 it is slower (70 ms against 42 ms), and it changes about 25% of the 8-bit pixels compared with fp32 (reproducibility test 7).
- Training: 11.8 min on one T4 (10 epochs), about $0.07, paid once for all three clients.

### Cost per client (assumptions: $0.35 per T4-hour, 60% utilisation)

| Client | Recommended configuration | Worst-case wait | GPUs | Cost per day | Cost per 1,000 images |
|---|---|---:|---:|---:|---:|
| A · Doodle (2 M/day, peak 3×) | DDIM-10, batches of 16 | 0.29 s | 1 | $8.40 | $0.004 |
| B · Northlight (500/week) | DDPM-1000, batches of 64, pay per use | 23 s per batch of 64 | on demand | about $0.03 per week | $0.057 |
| C · Atelier (10,000/day, peak 2×) | DDIM-100, one request at a time, per-request seed | 0.40 s | 1 | $8.40 | $0.84 |

### Doodle with each sampler (same trained model)

| Configuration | Worst-case wait | GPUs | Cost per day | Meets 1 s? |
|---|---:|---:|---:|---|
| DDPM-1000 | 3.89 s even alone | 450 | $3,780 | **no, at any price** |
| DDIM-250 | 0.98 s | 114 | $958 | yes (just) |
| DDIM-100 | 0.40 s | 47 | $395 | yes |
| DDIM-50 | 0.27 s | 32 | $269 | yes |
| DDIM-20 | 0.58 s | 2 | $16.80 | yes |
| DDIM-10 | 0.29 s | 1 | $8.40 | yes |

Changing only the sampler (DDPM-1000 to DDIM-10) turns an impossible service into one that runs on a single GPU for $8.40 a day. The large jump between DDIM-50 and DDIM-20 happens because only DDIM-20 and below are fast enough to wait for a batch of 16 and still answer within 1 s; with one request at a time, the GPU is used far less efficiently.

### Reproducibility (DDIM-100, the Atelier configuration)

All six pass/fail tests passed on the T4: same seed gives identical images, a request gives the same image alone or inside a batch of 16 when it has its own seed, the reloaded model gives identical images, and seeded DDPM is reproducible too. With one random generator for the whole batch, the same request gives a different image at a different batch position (only 30% of pixels identical): **per-request seeds are required for Atelier.**

### Risks and limits of these numbers

- **The costs rest on the assumptions above** (GPU price, 60% utilisation, Doodle peak 3×, our volume estimates for Northlight and Atelier). Each one is a single value in 5.5 and can be changed.
- **One GPU is a single point of failure** for Doodle and Atelier. A production service would run at least 2 (Doodle: $16.80 a day).
- **Doodle's single GPU has about 2× headroom over the assumed peak.** If the real peak is much higher than 3× the average, a second GPU is needed.
- **Only batch sizes 1, 16, 64 and 256 were measured.** Sizes in between (for example 8 for DDIM-50) could make the mid-range configurations cheaper for Doodle.
- **Bit-exact reproducibility is only guaranteed on the same GPU model and library versions.** Atelier's stored settings should include them.
- **The recommended configurations still need Part 4's quality measures.** Cheapest is not acceptable if the images are not.

## Reproducibility

- Determinism settings are in the first code cell (`CUBLAS_WORKSPACE_CONFIG`, `cudnn.deterministic`, `cudnn.benchmark = False`).
- `TRAIN = False` (Part 2) loads the saved model (downloaded automatically from the group repository if it is not in the Colab folder), so "Restart session and run all" reproduces every number without retraining.
- `USE_DRIVE = True` (Part 2) keeps the checkpoint on Google Drive.
- Per-request seeds make an image independent of its position in the batch, which a single random generator for the whole batch does not (tested in 5.6).
- Bit-exact results are only guaranteed on the same GPU model and library versions.

## Integration changes made to other parts

- First cell filled in (members, GPU, seeds, run order).
- Part 1: determinism settings added to the first code cell.
- Part 2: `USE_DRIVE` and `TRAIN` switches; the training loop itself is unchanged.
- Part 3: `part3_sampling_and_maths.ipynb` merged into section 3 without changing its code; its setup cells (imports, U-Net, schedule, data) are not repeated because Parts 1 and 2 already define them.

## Still to do

- Merge Part 4 and fill `QUALITY_RESULTS` (5.7) and `CLIENT_PLAN` (5.5).
- Run the whole notebook again on a Colab T4 after merging Part 4, so the outputs match the final code (about 13 min).
- Share the checkpoint on Drive and paste the link in the first cell.
