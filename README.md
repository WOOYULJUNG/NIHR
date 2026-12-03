# Noise-Injected Hopfield Retrieval (NIHR)

PyTorch code for **Shaping Latent Geometry with Noise-Injected Hopfield Dynamics** by Wooyul Jung, Youngseok Joo, Dohyun Yu, Suhyung Choi and Byoung-Tak Zhang (NeurReps 2025, Workshop on Symmetry and Geometry in Neural Representations).

## Method

The NIHR layer refines a representation $z_0$ by $T$ steps of Modern Hopfield retrieval over a learnable memory $C = [e_1, \dots, e_P] \in \mathbb{R}^{D \times P}$ of unit-norm vectors.
Each step injects Gaussian noise, normalises the state and retrieves:

$$\hat z_t = \frac{z_t + \xi_t}{\lVert z_t + \xi_t \rVert_2}, \qquad z_{t+1} = C\, \mathrm{softmax}\big(\beta\, C^\top \hat z_t\big), \qquad \xi_t \sim \mathcal{N}(0, \sigma^2 I).$$

With $\sigma = 0$ each step decreases the Modern Hopfield energy $E(z) = -\beta^{-1} \log \sum_i \exp(\beta\, z^\top e_i)$ and the state settles at a discrete attractor.
With $\sigma > 0$ the state can move between neighbouring basins, and memories placed along a manifold give a continuous attractor.
The number of steps $T$, the inverse temperature $\beta$, the memory size $P$ and the noise $\sigma$ set where the layer sits between these two regimes.
The layer can be placed between any two layers of a network, and the memory is initialised at random and trained with the rest of the network by the task loss.

In the code the layer applies $\tanh$ to its input before the first step.
The memory starts on the unit sphere; the similarities use the normalised memory, and the retrieved vector uses the memory as trained.
In the ResNet classifier the noise is also injected at test time, as in the code used for the paper; the autoencoder turns it off at test time.

## Files

| File | Content |
| --- | --- |
| `classification/model.py` | NIHR layer (`MH_update`, `Hopfield`) and the CIFAR-style ResNet-18 with the layer at a chosen stage |
| `classification/train.py` | Training on MNIST or CIFAR-10, evaluation on MNIST-C or CIFAR-10-C (Table 1) |
| `classification/utils.py` | PCA of the features at the insertion point (Appendix B) and their eigenspectrum |
| `autoencoder/models.py` | Convolutional MNIST encoder and decoder; autoencoder with the NIHR layer; AE, VAE and VQ-VAE baselines |
| `autoencoder/main.py` | Autoencoder training, then SSIM and linear-probe accuracy under input corruption (Section 3.1, Appendix D) |
| `autoencoder/utils.py` | Data, corruptions, metrics and the latent PCA figure |
| `geometry.py` | Retrieval with memories fixed on a ring or a sphere and the Jacobian spectrum at the final states (Appendix C) |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.4.
MNIST and CIFAR-10 are downloaded to `data/` on first use.
The corruption benchmarks are downloaded separately: MNIST-C ([Mu and Gilmer, 2019](https://zenodo.org/records/3239543)) goes to `data/mnist_c/<corruption>/{train,test}_{images,labels}.npy`, and CIFAR-10-C ([Hendrycks and Dietterich, 2019](https://zenodo.org/records/2535967)) goes to `data/CIFAR-10-C/<corruption>.npy` with `data/CIFAR-10-C/labels.npy`.

## Usage

All commands run from the repository root.

### Robust classification under corruptions (Table 1)

The settings follow Table 3 of the paper.
On MNIST the layer sits after the first residual stage ($D = 64$) with $P = 1024$, $\sigma = 0.01$, $\beta = 5$ and $T = 1$.
On CIFAR-10 it sits after the last residual stage ($D = 512$) with $P = 1024$, $\sigma = 0.01$, $\beta = 10$ and $T = 5$.
Training uses the code defaults: Adam with learning rate $10^{-3}$ and weight decay $10^{-4}$, batch size 128, 100 epochs and no data augmentation.

```bash
for seed in 0 1 2 3 4; do
  python classification/train.py --dataset mnist --seed $seed --data-dir data
  python classification/train.py --dataset mnist --seed $seed --data-dir data \
      --NIHR --NIHR_layer 1 --num_pattern 1024 --znoise 0.01 --beta 5 --hop_iter 1
  python classification/train.py --dataset cifar10 --seed $seed --data-dir data
  python classification/train.py --dataset cifar10 --seed $seed --data-dir data \
      --NIHR --NIHR_layer 4 --num_pattern 1024 --znoise 0.01 --beta 10 --hop_iter 5
done
```

Each run writes `checkpoints/<run name>/` with `best.pt`, `last.pt`, the training history `hist.json` and `final.json`, and appends its results to `checkpoints/<dataset>_c_results.csv`.
The clean accuracy reported in the paper is the best test accuracy over the epochs, and the corruption benchmark is evaluated with the last model; `final.json` keeps both clean accuracies.
MNIST-C has one severity, and each corruption is evaluated on its training and test images together.
The row "CIFAR-C (Gaussian)" of Table 1 is the `gaussian_noise` corruption of CIFAR-10-C.

The PCA of the features at the insertion point (Appendix B, Figure 2) is drawn from a trained run by repeating its command with `--eval-only --PCA`, which reloads `best.pt`.
`--eval-only --eval-c` re-evaluates the corruption benchmark with `best.pt`.

`--decay anneal --r_max 5` adds a retrieval timescale, $z_{t+1} = a\, z_t + (1-a)\, C\, \mathrm{softmax}(\beta C^\top \hat z_t)$, with $a$ annealed from 1 to $e^{-r_{\max}}$ over the first half of training.
This option was added for the author's thesis and is not part of the paper.

### Latent structure in autoencoders (Section 3.1, Appendix D, Table 2)

The defaults of `autoencoder/main.py` are the settings of Table 3 of the paper: latent dimension 10, $P = 256$, $\sigma = 0.05$, $\beta = 10$, $T = 5$, base channel width 32, binary cross-entropy, Adam with learning rate $10^{-4}$, batch size 100 and 1,000 epochs.

```bash
for seed in 0 1 2 3 4; do
  # Figures 1 and 4: number of retrieval steps
  for T in 1 5 10 15; do python autoencoder/main.py --model_name NIHR --hop_iter $T --seed $seed --csv_name steps; done
  # Table 2: inverse temperature, memory size and latent noise
  for b in 1 5 10 25;        do python autoencoder/main.py --model_name NIHR --beta $b        --seed $seed --csv_name beta;  done
  for P in 64 256 1024;      do python autoencoder/main.py --model_name NIHR --num_pattern $P --seed $seed --csv_name memory; done
  for s in 0.0 0.01 0.05 0.1; do python autoencoder/main.py --model_name NIHR --znoise $s     --seed $seed --csv_name noise; done
  # Baselines
  for m in AE VAE VQVAE; do python autoencoder/main.py --model_name $m --seed $seed --csv_name baselines; done
done
```

Each run appends one row per input corruption to `figures/table/mnist/<csv_name>.csv` with MSE, PSNR and SSIM of the reconstruction against the clean image, the linear-probe accuracy and the recall fraction (`Capacity`).
The row `none` and the `gaussian` rows 0.1 to 1.0 give the columns $\sigma_I = 0.0$ to $1.0$ of Table 2.
The 3-D PCA of the latent codes (Figures 1 and 5) is saved to `figures/latent/mnist_<model>/`, and the checkpoint to `pt/mnist_<model>/`.
The caption of Figure 5 states $T = 10$, but its $\beta = 10$ panel is the same image as the $T = 5$ panel of Figure 1, so the $\beta$ panels come from the runs above with the default `--hop_iter 5`.

Some settings of this code are not stated in the paper.

- The models train on the first 6,000 MNIST training images (`--train_num`); the test set has all 10,000 images.
- During the first half of training the NIHR autoencoder adds a sliced-Wasserstein term with weight 1 that pulls the similarity scores of the last step toward a uniform distribution on $[-1, 1]$ (`--kl_cost`, `--decay_step`); `--kl_cost 0` removes it.
- The linear probe is a linear classifier trained for 500 epochs with Adam (learning rate $10^{-3}$) on the latent codes of the clean training images and tested on the latent codes of corrupted test images.
- The VQ-VAE has one codebook of $P = 256$ entries, each matched to the whole code vector.

### Geometry-induced continuous attractors (Appendix C)

These runs take a few seconds each on a CPU ($D = 64$, $T = 10$, $\sigma = 0.05$, 5,000 random queries).

```bash
python geometry.py --geometry ring   --P 4    --beta 10    # Figure 3a
python geometry.py --geometry ring   --P 8    --beta 10
python geometry.py --geometry ring   --P 16   --beta 10    # Figure 3b
python geometry.py --geometry sphere --P 64   --beta 10    # Figure 3c
python geometry.py --geometry sphere --P 64   --beta 100   # Figure 3d
python geometry.py --geometry sphere --P 1024 --beta 10
```

Each run prints the memory usage, the mean energy after each update and the largest Jacobian eigenvalue magnitudes of one noise-free update at 10 final states, and saves a 3-D PCA of the final states with the memories.

## Results in the paper

Table 1: classification accuracy (%) on the corruption benchmarks, mean ± standard deviation over 5 seeds.

| Benchmark | Model | Clean | s1 | s2 | s3 | s4 | s5 | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST-C | ResNet | 99.47 ± 0.05 | – | – | – | – | – | 72.13 ± 2.19 |
| MNIST-C | ResNet+NIHR | 99.50 ± 0.02 | – | – | – | – | – | 80.56 ± 2.2 |
| CIFAR-10-C | ResNet | 84.78 ± 0.18 | 75.69 ± 0.68 | 70.39 ± 0.92 | 64.99 ± 1.03 | 58.51 ± 1.21 | 48.98 ± 1.04 | 63.71 ± 0.96 |
| CIFAR-10-C | ResNet+NIHR | 81.81 ± 0.64 | 73.93 ± 1.25 | 69.28 ± 1.29 | 64.58 ± 1.38 | 58.73 ± 1.38 | 51.00 ± 1.94 | 63.50 ± 1.31 |
| CIFAR-10-C (Gaussian) | ResNet | 84.78 ± 0.18 | 70.10 ± 1.74 | 55.40 ± 2.93 | 41.91 ± 4.14 | 36.36 ± 4.63 | 31.93 ± 4.86 | 47.14 ± 3.53 |
| CIFAR-10-C (Gaussian) | ResNet+NIHR | 81.81 ± 0.64 | 72.81 ± 2.30 | 63.83 ± 3.41 | 54.47 ± 4.21 | 49.75 ± 4.59 | 45.99 ± 4.75 | 57.37 ± 3.63 |

Table 2: SSIM and linear-probe accuracy (%) of MNIST autoencoders under Gaussian input noise of standard deviation $\sigma_I$, mean over 5 seeds.
Each block varies one setting of the NIHR autoencoder from $\beta = 10$, $P = 256$, $\sigma = 0.05$.

| Setting | SSIM 0.0 | SSIM 0.1 | SSIM 0.3 | SSIM 0.5 | SSIM 1.0 | Probe 0.0 | Probe 0.1 | Probe 0.3 | Probe 0.5 | Probe 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| β = 1 | 0.4598 | 0.4586 | 0.4439 | 0.4014 | 0.2769 | 49.71 | 49.73 | 49.00 | 44.81 | 26.72 |
| β = 5 | 0.7376 | 0.7301 | 0.6274 | 0.4454 | 0.2338 | 88.52 | 87.97 | 77.77 | 55.38 | 27.87 |
| β = 10 | 0.6795 | 0.6764 | 0.6358 | 0.5189 | 0.2872 | 87.32 | 87.17 | 82.36 | 65.30 | 31.49 |
| β = 25 | 0.5707 | 0.5695 | 0.5530 | 0.5046 | 0.3447 | 75.28 | 75.24 | 72.93 | 64.72 | 38.11 |
| P = 64 | 0.5952 | 0.5935 | 0.5800 | 0.5365 | 0.3566 | 82.19 | 82.23 | 81.07 | 74.41 | 43.64 |
| P = 256 | 0.6795 | 0.6764 | 0.6358 | 0.5189 | 0.2872 | 87.32 | 87.17 | 82.36 | 65.30 | 31.49 |
| P = 1024 | 0.7748 | 0.7657 | 0.6510 | 0.4494 | 0.2010 | 92.48 | 92.12 | 81.86 | 58.62 | 26.54 |
| σ = 0.0 | 0.7943 | 0.7457 | 0.4843 | 0.3208 | 0.1468 | 90.64 | 88.82 | 55.38 | 32.85 | 17.71 |
| σ = 0.01 | 0.7795 | 0.7607 | 0.5887 | 0.3960 | 0.2163 | 91.93 | 91.09 | 70.69 | 42.31 | 24.47 |
| σ = 0.05 | 0.6795 | 0.6764 | 0.6358 | 0.5189 | 0.2872 | 87.32 | 87.17 | 82.36 | 65.30 | 31.49 |
| σ = 0.1 | 0.6478 | 0.6457 | 0.6307 | 0.5802 | 0.3890 | 87.66 | 87.49 | 85.01 | 76.24 | 44.16 |
| AE | 0.8419 | 0.7774 | 0.5480 | 0.3974 | 0.2105 | 92.74 | 90.72 | 65.79 | 46.46 | 27.27 |
| VAE | 0.8475 | 0.7773 | 0.4631 | 0.2787 | 0.1162 | 91.24 | 88.12 | 49.39 | 29.69 | 17.69 |
| VQ-VAE | 0.5171 | 0.5100 | 0.3963 | 0.2851 | 0.2138 | 68.58 | 67.97 | 52.17 | 34.46 | 20.27 |

## License

MIT
