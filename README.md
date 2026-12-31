# PyTorch Basics: 7 Days of Practice

A set of hands-on notebooks for learning the core of PyTorch, from tensor operations to a character-level bigram language model and an image classifier. It serves as preparation for Stanford CS224N (NLP with deep learning) and CS336 (language modeling from scratch).

Each notebook covers one day: short explanations, coding exercises, and automatic tests. Reference answers are in `solutions/`.

## Contents

| Day | File | Topics |
|---|---|---|
| 1 | `day1_tensors.ipynb` | Creating tensors, indexing, broadcasting, matrix multiplication, pairwise distances, devices |
| 2 | `day2_shapes.ipynb` | Predicting shapes, splitting and merging heads, softmax, cross-entropy, embedding lookup, causal mask |
| 3 | `day3_autograd.ipynb` | Autograd, gradient accumulation, gradients by hand, linear regression using only tensors |
| 4 | `day4_nn_module.ipynb` | Implementing `nn.Linear`, MLP and parameter count, the `torch.optim` training loop |
| 5 | `day5_data_and_lm.ipynb` | `Dataset` / `DataLoader`, a character-level dataset, a bigram language model |
| 6 | `day6_fashion_mnist.ipynb` | Full project: overfitting one batch, training, accuracy, saving and loading |
| 7 | `day7_rewrite_and_debug.ipynb` | Rewriting from scratch, fixing 8 common bugs, a quick shape quiz, the weekly checklist |

## What I did

- **Wrote core operations by hand:** a numerically stable softmax, multi-head split and merge, a causal attention mask, and `nn.Linear`, each checked by automatic tests.
- **Trained a linear regression with only tensors and autograd,** and derived the MSE gradients by hand to confirm they match autograd. It recovered the true parameters (w = 3, b = -2) as w = 2.992, b = -2.004.
- **Built a character-level bigram language model,** including the dataset, data loaders, and training and validation loops. Validation loss fell from 3.68 to 1.86.
- **Trained an MLP classifier on FashionMNIST** that reached 86% validation accuracy after 5 epochs on a GPU.
- **Found and fixed 8 common PyTorch bugs,** including missing `zero_grad()`, silent broadcasting errors, dropout left on at inference, and CPU/GPU device mismatches.

## How to run

1. Install PyTorch and torchvision using the command from [pytorch.org](https://pytorch.org/get-started/locally/).
2. Install Jupyter and start it:

```
pip install jupyter
jupyter notebook
```

3. Open a notebook and run the cells from top to bottom. The cell after each exercise tests it and prints `✅ ... passed`.

A GPU is optional. Day 6 downloads the FashionMNIST dataset into `data/` on its first run.
