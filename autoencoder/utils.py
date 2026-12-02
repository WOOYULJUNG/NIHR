import os
import csv
import random
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms
from sklearn.decomposition import PCA
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from torch.utils.data import Subset

from models import MNISTConvAE, MNISTConvVAE, MNISTConvVQVAE, MNISTConvNIHR

PLOT_STYLE = {
    'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
}

# Models whose forward takes eval=True at test time (no latent noise, VAE uses the mean).
EVAL_FLAG_MODELS = ['VAE', 'NIHR']


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


class MNISTDataset(torch.utils.data.Dataset):
    """MNIST as (input, target, label); input and target are the same clean image."""

    def __init__(self, dataroot='data', isTrain=False, download=True):
        self.dataset = torchvision.datasets.MNIST(root=dataroot, train=isTrain, download=download,
                                                  transform=transforms.ToTensor())

    def __getitem__(self, index):
        img, label = self.dataset[index][0], self.dataset[index][1]
        return img.clone(), img.clone(), label

    def __len__(self):
        return len(self.dataset)


def get_data(data_dir, batch_size, train_num):
    """Training loader on the first train_num MNIST training images, and the full MNIST test loader."""
    train = MNISTDataset(dataroot=data_dir, isTrain=True, download=True)
    test = MNISTDataset(dataroot=data_dir, isTrain=False, download=True)
    train_subset = Subset(train, list(range(len(train)))[:train_num])

    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    return train_loader, test_loader


def get_model(args):
    if args.model_name == 'NIHR':
        model = MNISTConvNIHR(args=args)
    elif args.model_name == 'AE':
        model = MNISTConvAE(feature_dim=args.feature_dim, latent_dim=args.latent_dim * args.num_head)
    elif args.model_name == 'VAE':
        model = MNISTConvVAE(feature_dim=args.feature_dim, latent_dim=args.latent_dim * args.num_head)
    elif args.model_name == 'VQVAE':
        model = MNISTConvVQVAE(feature_dim=args.feature_dim, latent_dim=args.latent_dim, num_embeddings=args.num_pattern)
    return model.to(args.device)


def get_loss(args, recon_batch, img_y, loss_dict, epoch, loss_function):
    """Reconstruction loss plus the weighted auxiliary terms; the NIHR sliced-Wasserstein term stops after decay_step."""
    rec_loss = loss_function(recon_batch, img_y)
    loss = rec_loss
    log_parts = [f'rec: {rec_loss:.6f}']
    if epoch > args.decay_step and args.model_name == 'NIHR':
        args.al_cost = args.kl_cost = 0.0
    weight_map = {'align': args.al_cost, 'kl': args.kl_cost}
    if loss_dict is not None:
        for key, weight in weight_map.items():
            if key in loss_dict:
                current_loss = loss_dict[key] * weight
                loss += current_loss
                log_parts.append(f'{key}: {current_loss:.6f}')
        if 'perplexity' in loss_dict:
            log_parts.append(f'perplexity: {loss_dict["perplexity"]:.6f}')
    return loss, log_parts


def apply_noise(data, noise_type='gaussian', noise_std=0.05, mask_ratio=0.3):
    if noise_type == 'none':
        return data
    elif noise_type == 'gaussian':
        return data + noise_std * torch.randn_like(data)
    elif noise_type == 'mask':          # zero the bottom mask_ratio of the rows
        noisy = data.clone()
        b, c, h, w = data.size()
        cutoff = int(h * mask_ratio)
        noisy[:, :, h - cutoff:, :] = 0
        return noisy
    elif noise_type == 'saltpepper':
        rand = torch.rand_like(data)
        noisy = data.clone()
        noisy[rand < mask_ratio / 2] = 0.0
        noisy[rand > 1 - mask_ratio / 2] = 1.0
        return noisy
    elif noise_type == 'block':         # zero mask_ratio of the 4 x 4 patches
        b, c, h, w = data.size()
        total_patches = 16
        patch_size = h // 4
        noisy = data.clone()
        num_mask = int(total_patches * mask_ratio)
        for idx in random.sample(range(total_patches), num_mask):
            row, col = idx // 4, idx % 4
            noisy[:, :, row * patch_size:(row + 1) * patch_size, col * patch_size:(col + 1) * patch_size] = 0.0
        return noisy
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")


def save_metrics_to_csv(csv_name, model_name, name, metrics, acc=None, capacity=None, noise_type=None, noise_ratio=None):
    row = {
        "Model": model_name,
        "Experiment": name,
        "NoiseType": noise_type,
        "NoiseRatio": noise_ratio,
        "MSE": metrics["MSE"],
        "PSNR": metrics["PSNR"],
        "SSIM": metrics["SSIM"],
        "Accuracy": acc,
        "Capacity": capacity,
    }
    csv_path = os.path.join("figures/table/mnist", f"{csv_name}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def get_figure_reconstructions_all(args, name, noise_type, noise_ratio, reconstructions, originals,
                                   noisy_reconstructions, noisy_originals, train):
    """MSE, PSNR and SSIM between the clean images and the reconstructions of the corrupted inputs; saves a 4 x 10 image grid."""
    reconstructions = torch.cat(reconstructions, dim=0)
    originals = torch.cat(originals, dim=0)
    noisy_reconstructions = torch.cat(noisy_reconstructions, dim=0)
    noisy_originals = torch.cat(noisy_originals, dim=0)

    channels, img_size = 1, 28

    def tensor_to_numpy(t):
        return t.view(-1, channels, img_size, img_size).cpu().permute(0, 2, 3, 1).numpy()

    recon_np = tensor_to_numpy(reconstructions)
    orig_np = tensor_to_numpy(originals)
    noisy_recon_np = tensor_to_numpy(noisy_reconstructions)
    noisy_orig_np = tensor_to_numpy(noisy_originals)

    mse_list, psnr_list, ssim_list = [], [], []
    for i in range(orig_np.shape[0]):
        x, x_hat = orig_np[i].squeeze(), noisy_recon_np[i].squeeze()
        mse_list.append(mean_squared_error(x, x_hat))
        psnr_list.append(peak_signal_noise_ratio(x, x_hat, data_range=1.0))
        ssim_list.append(structural_similarity(x, x_hat, channel_axis=None, data_range=1.0))

    metrics = {"MSE": np.mean(mse_list), "PSNR": np.mean(psnr_list), "SSIM": np.mean(ssim_list)}
    print(f"MSE: {metrics['MSE']:.4f}, PSNR: {metrics['PSNR']:.2f}, SSIM: {metrics['SSIM']:.4f}")

    rows = [
        ("Original", orig_np),
        ("Reconstructed", recon_np),
        ("Noisy Input", noisy_orig_np),
        ("Noisy Recon", noisy_recon_np),
    ]
    plt.figure(figsize=(10 * 2, len(rows) * 2))
    plt.rcParams.update(PLOT_STYLE)
    for row_idx, (title, images) in enumerate(rows):
        for col_idx in range(10):
            plt.subplot(len(rows), 10, row_idx * 10 + col_idx + 1)
            plt.imshow(np.clip(images[col_idx], 0, 1).squeeze(), cmap='gray')
            plt.axis('off')
            if col_idx == 0:
                plt.text(-20, img_size // 2, title, fontsize=12, va='center', ha='right')
    plt.tight_layout()
    save_dir = f'figures/reconstructions/mnist_{args.model_name}/{name}' + ('_train' if train else '')
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f'{save_dir}/{noise_type}_{noise_ratio}.png', bbox_inches='tight')
    plt.close()

    return metrics


def extract_latent_features(args, model, data_loader, device, noise_type=None, noise_ratio=0.0):
    """Latent codes (after the NIHR layer for NIHR, the mean for VAE, the quantized code for VQ-VAE) and labels."""
    model.eval()
    zs, labels = [], []
    with torch.no_grad():
        for x, _, label in data_loader:
            if noise_type is not None:
                x = apply_noise(x, noise_type=noise_type, noise_std=noise_ratio, mask_ratio=noise_ratio)
            x = x.to(device)
            z_e = model.encoder(x)
            if args.model_name == 'AE':
                z = z_e
            elif args.model_name == 'VAE':
                z, _ = torch.chunk(z_e, 2, dim=1)
            elif args.model_name == 'VQVAE':
                z, _, _ = model.quantizer(z_e)
            elif args.model_name == 'NIHR':
                z, _ = model.mh_update(z_e, eval=True)
            zs.append(z.detach().cpu())
            labels.append(label.cpu())
    zs = torch.cat(zs, dim=0).to(device)
    labels = torch.cat(labels, dim=0).to(device)
    return zs, labels


def get_figure_latent(args, name, model, train_loader):
    """3-D PCA of the latent codes of the training images, coloured by class, saved to figures/latent/."""
    zs, labels = extract_latent_features(args, model, train_loader, args.device)
    z_np = zs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()
    z_pca3 = PCA(n_components=3).fit_transform(z_np)

    save_dir = os.path.join('figures', 'latent', f"mnist_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)

    fig = plt.figure(figsize=(6, 5))
    plt.rcParams.update(PLOT_STYLE)
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    num_classes = len(np.unique(y_np))
    for class_id in np.unique(y_np):
        idx = y_np == class_id
        ax.scatter(z_pca3[idx, 0], z_pca3[idx, 1], z_pca3[idx, 2],
                   c=[class_id] * np.sum(idx), cmap='tab10', vmin=0, vmax=num_classes - 1,
                   label=f"Class {class_id}", s=5)
    ax.set_title('')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{name}_latent.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved latent visualization to {out_path}")
