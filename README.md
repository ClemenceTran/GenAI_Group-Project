# GenAI_Group-Project
# One Model, Three Clients: diffusion image generation from scratch

Final capstone project for the MSc2 Generative AI course (ECE), *Gen AI and Diffusion Models*.

We built, trained and evaluated a diffusion model on Fashion-MNIST, with every generative component written from scratch in PyTorch. The model is trained once and studied with different sampling procedures. We then recommend how to run it for three fictional clients of a start-up:

- **Doodle** (drawing app): needs a fast, cheap preview at very high volume.
- **Northlight Pictures** (film studio): needs the best quality and variety, with no time constraint.
- **Atelier** (design tool): needs the same settings to give exactly the same image every time.

## Key results

Same trained DDPM U-Net (10 epochs), Tesla T4 GPU. Time per image is the batch generation time divided by the batch size. MMD² measures how close the images are to real test images (lower is better).

| Configuration | Network evaluations | Time per image | MMD² | Diversity |
|---|---|---|---|---|
| DDPM, 1,000 steps | 1,000 | 0.325 s | 0.054 | 0.228 |
| DDIM, 250 steps | 250 | 0.087 s | 0.056 | 0.230 |
| DDIM, 100 steps | 100 | 0.047 s | 0.059 | 0.227 |
| DDIM, 50 steps | 50 | 0.018 s | 0.065 | 0.223 |
| DDIM, 20 steps | 20 | 0.007 s | 0.090 | 0.207 |
| DDIM, 10 steps | 10 | 0.004 s | 0.142 | 0.181 |
| DDIM, 5 steps | 5 | 0.002 s | 0.271 | 0.135 |

- DDIM with 50 steps is about 18 times faster than DDPM with 1,000 steps, with a small loss in quality.
- Below 20 steps, quality and diversity drop sharply.
- The same seed gives identical images in all seven configurations (same session, same GPU).
- Limits: Fashion-MNIST is small and grayscale, the metrics are hand-made proxies, and reproducibility was tested on one setup only.

## Repository contents

| File | What it is |
|---|---|
| `code.ipynb` | The full notebook (data, model, sampling, evaluation, cost and reproducibility), with outputs |
| `fashion_mnist_ddpm_unet.pt` | The trained model |
| `model_training.md` | Notes on the model and its training |
| `cost_reproducibility_integration.md` | Notes on the cost and reproducibility part |
| `evaluation_results.csv`, `real_baseline.csv`, `reproducibility.csv`, `run_metadata.json` | Measured results and run settings |
| `01_image_grid.png` to `06_tradeoff.png` | Figures from the evaluation |
| `part3_sampling_and_maths.ipynb` | Original notebook for the sampling and maths part |

## How to run

1. Open `code.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Run **Runtime → Restart session and run all**. It takes about 14 minutes. Fashion-MNIST downloads automatically.
3. The trained model is loaded instead of retrained. The training code is in the notebook (section 2.5) and can be switched on.

## Team and roles

| Part | Content | Person |
|---|---|---|
| 1 | Data preparation and problem formulation | Ngoc Phuong TRAN |
| 2 | Model architecture and training | Ashwini PILLANNA |
| 3 | Sampling and mathematical verification | Brahim CHAMAKH |
| 4 | Evaluation | Lavish MITTAL |
| 5 | Cost, reproducibility and integration | Mouhaned HADDAD |

## References

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*, 2020. https://arxiv.org/abs/2006.11239
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models*, 2021. https://arxiv.org/abs/2010.02502
- Gretton et al. *A Kernel Two-Sample Test*, JMLR 13, 2012. https://www.jmlr.org/papers/v13/gretton12a.html
