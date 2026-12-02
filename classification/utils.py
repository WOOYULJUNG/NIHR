import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

PLOT_STYLE = {
    'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
}


def extract_latent_features(args, model, data_loader, device):
    """Features at the NIHR insertion point of every training image (after the NIHR layer when it is on), with labels.

    For an insertion point inside the network every spatial position is one feature vector, labelled with its image's label.
    The NIHR layer is called as in the forward pass, so its noise is applied here too.
    """
    model.eval()
    stem = lambda x: model.maxpool(model.relu(model.bn1(model.conv1(x))))
    stages = [stem, model.layer1, model.layer2, model.layer3, model.layer4]
    zs, labels = [], []
    with torch.no_grad():
        for x, label in data_loader:
            x = x.to(device)
            for i, stage in enumerate(stages):
                x = stage(x)
                if i == args.NIHR_layer:
                    break
            if args.NIHR_layer <= 4:
                B, C, H, W = x.shape
                z = x.permute(0, 2, 3, 1).reshape(-1, C)
                if args.NIHR:
                    z, _ = model.layer5(z)
                label = label.repeat_interleave(H * W)
            elif args.NIHR_layer == 5:
                x = model.avgpool(x)
                if args.NIHR:
                    z, _ = model.layer5(x)
                else:
                    z = x.view(x.size(0), -1)
            zs.append(z.detach().cpu())
            labels.append(label.cpu())
    zs = torch.cat(zs, dim=0).to(device)
    labels = torch.cat(labels, dim=0).to(device)
    return zs, labels


def get_figure_latent(args, name, model, train_loader, device):
    """3-D PCA of the features at the insertion point (10,000 random vectors), saved to figures/latent/."""
    zs, labels = extract_latent_features(args, model, train_loader, device)
    z_np = zs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    num_queries = 10000
    if z_np.shape[0] > num_queries:
        indices = np.random.choice(z_np.shape[0], num_queries, replace=False)
        z_np = z_np[indices]
        y_np = y_np[indices]

    z_pca3 = PCA(n_components=3).fit_transform(z_np)

    save_dir = os.path.join('figures', 'latent')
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
    out_path = os.path.join(save_dir, f"{name[1:]}_latent.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved latent visualization to {out_path}")


def get_figure_eigen(args, name, model, train_loader, device):
    """Eigenspectrum of the feature covariance on log-log axes with its fitted slope, saved to figures/eigenspectrum/."""
    model.eval()
    z_final, _ = extract_latent_features(args, model, train_loader, device)
    num_queries = 10000
    if z_final.shape[0] > num_queries:
        indices = np.random.choice(z_final.shape[0], num_queries, replace=False)
        z_final = z_final[indices]
    z_final = z_final.detach().cpu().numpy()

    data_c = z_final - z_final.mean(axis=0, keepdims=True)
    eig = np.linalg.eigvalsh(np.cov(data_c, rowvar=False))[::-1]   # descending
    lx = np.log10(np.arange(1, len(eig) + 1))
    ly = np.log10(eig + 1e-20)
    slope, _ = np.polyfit(lx, ly, 1)

    plt.figure(figsize=(6, 4))
    plt.rcParams.update(PLOT_STYLE)
    plt.plot(lx, ly, 'o-', label=f'Final (slope={slope:.2f})')
    plt.xlabel('log(Index)')
    plt.ylabel('log(Eigenvalue)')
    plt.title('Eigenspectrum Comparison')
    plt.legend()
    plt.tight_layout()

    save_dir = os.path.join('figures', 'eigenspectrum')
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{name[1:]}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved eigenspectrum plot to {out_path}")
    return {'final': slope}
