# Lab 13 – Part 1: Vision Transformer (ViT) vs. CNN

**Registration No.:** FA23-BAI-012
**Personalization:** last two non-zero digits → `d1 = 1`, `d2 = 2` → `random_seed = (1 × 10) + 2 = 12`

**Notebook:** `Lab13_Part1_ViT_vs_CNN_012.ipynb` (PyTorch, runs on Google Colab)

---

## Overview

This notebook trains and compares two image classifiers on a small CIFAR-10 subset, then tests how each behaves when the spatial layout of the test images is scrambled.

| Item | Setting |
|---|---|
| Classes | Airplane, Automobile, Bird, Cat (4 classes) |
| Training images | 2,000 (500 per class) |
| Test images | 500 (125 per class) |
| Epochs | 10 |
| Optimizer | Adam, learning rate 1e-3, batch size 64 |
| Seed | 12 (set for Python, NumPy and PyTorch) |

### Model A: Standard CNN
- 3 × [Conv2D → ReLU → MaxPool] blocks with 16, 32 and 64 channels
- Linear classification head (64 × 4 × 4 → 4)

### Model B: Mini-ViT
- Non-overlapping 4 × 4 patches → 8 × 8 = 64 tokens
- Embedding dimension D = 32, plus a learnable [CLS] token and learnable positional embeddings
- 2 Transformer encoder blocks, 2 attention heads
- Classification from the [CLS] token

### Controlled experiment
1. Train both models on the original (unshuffled) training set.
2. Build a **patch-shuffled test set**: each 32 × 32 test image is split into a 4 × 4 grid of 16 blocks (8 × 8 pixels each) and the blocks are randomly permuted, using a different permutation per image (seeded with 12).
3. Evaluate both models on the original test set and the shuffled test set.

---

## How to run

1. Open [Google Colab](https://colab.research.google.com) and upload the notebook (File → Upload notebook).
2. Select **Runtime → Change runtime type → T4 GPU** (a CPU also works, but is slower).
3. Select **Runtime → Run all**.
4. CIFAR-10 downloads automatically on the first run. No other setup or installs are needed, since Colab already includes PyTorch, torchvision, pandas and matplotlib.

---

## Notebook contents

| Section | What it does |
|---|---|
| 1. Setup & personal seed | Sets `d1`, `d2`, computes the seed, fixes all random generators |
| 2. Data | Builds the 4-class subset and normalizes it |
| 3. Corrupted test set | Block shuffling function and a before/after image preview |
| 4. Model A | CNN definition |
| 5. Model B | Mini-ViT definition |
| 6. Helpers | Training loop (with timing) and evaluation function |
| 7. Training | Trains both models for 10 epochs |
| 8. Evaluation | Produces the **required results table** and a bar chart |
| 9. Optional check | Averages accuracy over 10 different random shuffles |

---

## Output (the required results table)

The notebook prints a table with these rows for both models:

- Total trainable parameters
- Training time (10 epochs)
- Accuracy on the original test set (%)
- Accuracy on the patch-shuffled test set (%)
- Accuracy drop (Δ%)

Copy the values from **your own run** into your lab report. Results vary slightly with hardware (GPU vs CPU), so report the numbers you actually obtained.

---

## Notes

- The shuffle grid uses 8 × 8-pixel blocks, which is different from the ViT's 4 × 4-pixel patches. This follows the assignment as written.
- With only 2,000 training images, the Mini-ViT is expected to be less accurate than the CNN on the original test set. Discuss the accuracy drop (Δ%) when explaining inductive bias, and be honest about what your run actually shows.
- To use different digits, edit `d1` and `d2` in the first code cell; the seed updates automatically.

## Requirements

Python 3, PyTorch, torchvision, NumPy, pandas, matplotlib (all preinstalled on Google Colab).
