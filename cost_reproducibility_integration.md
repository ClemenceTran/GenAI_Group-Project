# Part 5 – Cost, Reproducibility and Integration

## Overview

This part answers the CTO's practical questions with measurements on our own GPU: how long one image takes, how many network evaluations it needs, what it costs at each client's volume, and whether the same request always gives the same image. It also brings every part together in the single `code.ipynb` required by the brief.

All code is in section 5 of `code.ipynb`. Every number below comes from the notebook's final T4 run (outputs saved in the notebook); only the training time comes from the earlier Part 2 training run.

## What is in section 5

| Section | Content |
|---|---|
| 5.1 | Versions, GPU, seeds and determinism settings |
| 5.2 | Checks the shared trained model (SHA-256 fingerprint of the weights: `9561ec2f0a9b40f0`) |
| 5.3 | `p5_sample`: the Part 3 DDPM/DDIM equations, extended with per-request seeds and optional fp16; check that it gives the same images as Part 3 (difference 0) |
| 5.3a | Quality and diversity of each configuration, from Part 4 (fp16 measured again) |
| 5.4 | Timing of every configuration at batch sizes 1, 16, 64 and 256; time against number of network evaluations (NFE) |
| 5.5 | Cost model per client: GPUs needed, wait per request (batch fill + generation), cost per day and per 1,000 images |
| 5.6 | Reproducibility tests (pass/fail) and a saved reference for the "days later" check |
| 5.7 | Summary table: one row per configuration, as required by the brief |
| 5.8 | Critical discussion and limits |
| 5.9 | Run metadata (versions, seeds, time per part) and a ZIP of all result files |

## Results on the T4

### Speed and quality per configuration

| Configuration | NFE | One image alone (batch 1) | Per image at the fastest batch | MMD² (lower = better) | Diversity |
|---|---:|---:|---:|---:|---:|
| DDPM-1000 (stochastic) | 1000 | 3.91 s | 0.335 s (batch 64) | 0.054 | 0.228 |
| DDIM-250 | 250 | 0.877 s | 0.087 s (batch 64) | 0.056 | 0.230 |
| DDIM-100 | 100 | 0.342 s | 0.035 s (batch 64) | 0.059 | 0.227 |
| DDIM-50 | 50 | 0.180 s | 0.017 s (batch 64) | 0.064 | 0.223 |
| DDIM-20 | 20 | 0.114 s | 0.0070 s (batch 64) | 0.090 | 0.207 |
| DDIM-10 | 10 | 0.051 s | 0.0035 s (batch 64) | 0.142 | 0.181 |
| DDIM-5 | 5 | 0.020 s | 0.0017 s (batch 64) | 0.271 | 0.135 |
| DDIM-10 fp16 | 10 | 0.059 s | 0.0028 s (batch 256) | 0.142 | 0.181 |

- **Time is proportional to the number of network evaluations.** At batch 1, time = 3.90 ms × NFE − 15 ms (R² = 0.999). Any step count can therefore be priced from one number.
- **Batching makes each image 10–16× cheaper** (batch 1 against batch 64). Batch 256 was *slower* per image than batch 64 for every fp32 configuration, so the cost model uses the fastest measured batch, not the largest.
- **Half precision (fp16)** gives the same quality as fp32 for DDIM-10, is only faster at large batches, is slower at batch 1 (59 ms against 51 ms), and changes about 25% of the 8-bit pixels (test 7 below).
- **Training:** 11.8 min on one T4 (10 epochs), about $0.07, paid once for all three clients.

### Cost per client

Assumptions (all in one dictionary in 5.5): $0.35 per T4-hour (illustrative price), 60% utilisation, peak traffic 3× (Doodle), 1× (Northlight) and 2× (Atelier) the average, 500 images per week for Northlight and 10,000 per day for Atelier (our estimates).

| Client | Recommended configuration | Wait per request | GPUs | Cost per day | Cost per 1,000 images |
|---|---|---:|---:|---:|---:|
| A · Doodle (2 M/day) | DDIM-50, one request at a time | 0.18 s | 21 | $176.40 | $0.088 |
| B · Northlight (500/week) | DDPM-1000, batches of 64, pay per use | 21.5 s per batch of 64 | on demand | about $0.03 per week | $0.054 |
| C · Atelier (10,000/day) | DDIM-250, one request at a time, per-request seed | 0.88 s | 1 | $8.40 | $0.84 |

### Doodle: cost against quality for each sampler

| Configuration | Batch | Wait | GPUs | Cost per day | Meets 1 s? | MMD² |
|---|---:|---:|---:|---:|---|---:|
| DDPM-1000 | 1 | 3.91 s | 453 | $3,805 | **no, at any price** | 0.054 |
| DDIM-250 | 1 | 0.88 s | 102 | $857 | yes | 0.056 |
| DDIM-100 | 1 | 0.34 s | 40 | $336 | yes | 0.059 |
| **DDIM-50 (recommended)** | 1 | 0.18 s | 21 | $176 | yes | 0.064 |
| DDIM-20 | 16 | 0.58 s | 2 | $16.80 | yes | 0.090 |
| DDIM-10 | 16 | 0.29 s | 1 | $8.40 | yes | 0.142 |
| DDIM-5 | 16 | 0.25 s | 1 | $8.40 | yes | 0.271 |

- **DDPM cannot serve Doodle:** one preview takes 3.9 s even alone.
- **DDIM-50 was chosen for its quality,** but it is 10× more expensive than DDIM-20 because it has to serve one request at a time: at batch 16 its wait is 1.01 s, just over the limit. Batch sizes between 1 and 16 (for example 8) were not measured and would probably lower its cost a lot. This is the main open question in the cost study.
- **The choice is a business decision:** DDIM-50 ($176/day, better quality), DDIM-20 ($16.80/day, MMD² 0.090) or DDIM-10 ($8.40/day, MMD² 0.142).

### Reproducibility (DDIM-250, the Atelier configuration)

| Test | Result |
|---|---|
| 1. Same seed, run twice | identical (PASS) |
| 2. Different seed | different (PASS) |
| 3. Own seed, alone vs inside a batch of 16 | identical 8-bit pixels (PASS); float values differ by at most 3·10⁻⁶ |
| 4. One random generator for the whole batch, same request at another position | different, only 30% of pixels identical (PASS: shows the problem) |
| 5. DDPM with every noise draw seeded | identical (PASS) |
| 5b. DDPM, noise not seeded | different (PASS) |
| 6. Model reloaded from disk | identical (PASS) |
| 7. fp16 vs fp32, same seed | 75.5% of pixels identical (measured) |

**Per-request seeds are required for Atelier**: with one generator for the whole batch, an image depends on its position in the batch.

## Risks and limits

- **The costs rest on the assumptions above.** Each is a single value in 5.5 and can be changed.
- **Doodle's DDIM-50 cost ($176/day) is probably overestimated,** because intermediate batch sizes were not measured.
- **One GPU is a single point of failure** for Atelier (and for Doodle with DDIM-10 or DDIM-20). A production service would run at least 2.
- **Reproducibility was only tested within one session.** A reference was saved, but it has not yet been compared from a later session. Identical images are only expected on the same GPU model, software versions, precision and batch size.
- **The cost model counts GPU time only:** no network time, queueing, cold starts or other operating costs.
- **Quality is measured with hand-made proxies** (MMD² and pixel diversity, Part 4) on Fashion-MNIST, a small grayscale stand-in for the clients' images.

## Reproducibility setup

- Determinism settings are at the top of the notebook (`CUBLAS_WORKSPACE_CONFIG`) and in 5.1 (`cudnn.deterministic`, `cudnn.benchmark = False`, deterministic algorithms).
- `RUN_TRAINING = False` (Part 2) loads the shared trained model, downloaded from the group repository and checked against its git hash, so "Restart session and run all" reproduces the results without retraining.
- `USE_DRIVE = True` (Part 2) stores the checkpoints on Google Drive.
- The whole notebook runs in about 14 minutes on a T4 (Part 5: about 11 minutes, mostly the 1,000-step DDPM benchmark).

## Still to do

- Share the trained model on Google Drive and paste the link in the first cell.
- Compare the saved Atelier reference from a new Colab session (download `genai_integrated_results.zip`, upload `atelier_reference.pt` into `results/`, rerun 5.6).
- Optional: measure batch sizes 8 and 32 to price DDIM-50 for Doodle more accurately.
