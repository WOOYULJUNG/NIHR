"""Train a ResNet-18 with or without an NIHR layer on MNIST, CIFAR-10 or CIFAR-100, then evaluate on the -C benchmark.

- CIFAR-style ResNet-18 (3x3 stem, no maxpool)
- No data augmentation (normalisation only)
- Adam; best and last checkpoints are saved
- After training, the last model is evaluated on MNIST-C / CIFAR-10-C; --eval-only reloads the best checkpoint
"""
import argparse, os, random, json, time
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T
from model import ResNet18_NIHR
from utils import get_figure_latent, get_figure_eigen

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x


def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


C_MEAN_STD = {
    "cifar10":  ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "mnist":    ((0.1307,), (0.3081,)),
}

CIFAR_C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression"
]

MNIST_C_CORRUPTIONS = [
    "brightness", "canny_edges", "dotted_line", "fog", "glass_blur", "impulse_noise",
    "motion_blur", "rotate", "scale", "shear", "shot_noise", "spatter", "stripe",
    "translate", "zigzag"
]


# -------------------- data --------------------
def build_dataloaders(dataset: str, data_dir: str, batch_size: int, workers: int):
    mean, std = C_MEAN_STD[dataset]
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    if dataset == "mnist":
        train_set = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=tf)
        test_set = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=tf)
        num_classes = 10
    elif dataset == "cifar10":
        train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tf)
        test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf)
        num_classes = 10
    elif dataset == "cifar100":
        train_set = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True, transform=tf)
        test_set = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True, transform=tf)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=workers, pin_memory=True)
    return train_loader, test_loader, num_classes


class C_Dataset(Dataset):
    """One corruption (and severity) of CIFAR-10-C / CIFAR-100-C, or one corruption of MNIST-C (train and test splits together)."""

    def __init__(self, dataset, root: str, corruption: str, severity: int, transform=None):
        if dataset in ['cifar10', 'cifar100']:
            data_all = np.load(os.path.join(root, f"{corruption}.npy"))    # (50000, 32, 32, 3), 5 severities
            labels_all = np.load(os.path.join(root, "labels.npy"))         # (50000,)
            n_per = data_all.shape[0] // 5
            s = int(severity)
            start, end = (s - 1) * n_per, s * n_per
            self.data = data_all[start:end]
            self.labels = labels_all[start:end]
        elif dataset == 'mnist':
            test_data_all = np.load(os.path.join(root, f"{corruption}/test_images.npy"))     # (10000, 28, 28, 1)
            test_labels_all = np.load(os.path.join(root, f"{corruption}/test_labels.npy"))
            train_data_all = np.load(os.path.join(root, f"{corruption}/train_images.npy"))   # (60000, 28, 28, 1)
            train_labels_all = np.load(os.path.join(root, f"{corruption}/train_labels.npy"))
            data_all = np.concatenate([train_data_all, test_data_all], axis=0)
            labels_all = np.concatenate([train_labels_all, test_labels_all], axis=0)
            self.data = data_all[:, :, :, 0]
            self.labels = labels_all
        self.transform = transform

    def __len__(self): return self.data.shape[0]

    def __getitem__(self, i: int):
        img = Image.fromarray(self.data[i])
        y = int(self.labels[i])
        if self.transform: img = self.transform(img)
        return img, y


@torch.no_grad()
def evaluate_c(args, model, run_name, device, test_acc, save_csv: bool = True):
    mean, std = C_MEAN_STD[args.dataset]
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    if args.dataset == 'cifar10':
        c_root = os.path.join(args.data_dir, "CIFAR-10-C")
        corrs = [c for c in CIFAR_C_CORRUPTIONS if os.path.isfile(os.path.join(c_root, f"{c}.npy"))]
        sevs = [1, 2, 3, 4, 5]
    elif args.dataset == 'cifar100':
        c_root = os.path.join(args.data_dir, "CIFAR-100-C")
        corrs = [c for c in CIFAR_C_CORRUPTIONS if os.path.isfile(os.path.join(c_root, f"{c}.npy"))]
        sevs = [1, 2, 3, 4, 5]
    elif args.dataset == 'mnist':
        c_root = os.path.join(args.data_dir, "mnist_c")
        corrs = [c for c in MNIST_C_CORRUPTIONS if os.path.isfile(os.path.join(c_root, f"{c}/test_images.npy"))]
        sevs = [1]
    print(corrs)
    if not corrs:
        raise FileNotFoundError(f"No {args.dataset}-C npy files found at {c_root}")

    per_corr_mean = {}
    per_sev_accs = {s: [] for s in sevs}

    model.eval()
    results = []  # (corruption, severity, accuracy) for every pair

    for corr in corrs:
        sev_accs = []
        for sev in sevs:
            ds = C_Dataset(args.dataset, c_root, corr, sev, transform=tf)
            dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
            correct, total = 0, 0
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits, _ = model(x)
                pred = logits.argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
            acc = 100.0 * correct / total
            print(f"corr{corr}, sev{sev}: {acc:.2f}%")
            sev_accs.append(acc)
            per_sev_accs[sev].append(acc)
            results.append((corr, sev, acc))
        per_corr_mean[corr] = float(np.mean(sev_accs))

    sev_mean = {sev: float(np.mean(per_sev_accs[sev])) for sev in sevs}
    overall_mean = float(np.mean(list(per_corr_mean.values())))

    if save_csv:
        os.makedirs(args.outdir, exist_ok=True)
        csv_path = os.path.join(args.outdir, f"{args.dataset}_c_results.csv")
        import csv
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(["run_name", "section", "key", "severity", "acc", "dataset"])
            if test_acc is not None:
                w.writerow([run_name, "clean", "", "", f"{test_acc:.4f}", args.dataset])
            for corr, sev, acc in results:
                w.writerow([run_name, "corruption", corr, sev, f"{acc:.4f}", args.dataset])
            for corr in sorted(per_corr_mean.keys()):
                w.writerow([run_name, "corruption_mean", corr, "", f"{per_corr_mean[corr]:.4f}", args.dataset])
            for sev in sevs:
                w.writerow([run_name, "severity_mean", "", sev, f"{sev_mean[sev]:.4f}", args.dataset])
            w.writerow([run_name, "overall", "mean", "", f"{overall_mean:.4f}", args.dataset])
            w.writerow([])
        print(f"[{args.dataset}-C] Acc CSV saved: {csv_path}")

    sev_line = "  ".join([f"s{sev}:{sev_mean[sev]:.2f}%" for sev in sevs])
    print(f"[{args.dataset}-C] overall mean: {overall_mean:.2f}% | severity-wise: {sev_line}")

    return {
        "per_corr_mean": per_corr_mean,
        "sev_mean": sev_mean,
        "overall_mean": overall_mean,
    }


# -------------------- train/eval --------------------
def accuracy(logits, targets):
    return (logits.argmax(dim=1) == targets).float().mean().item() * 100.0


def train_one_epoch(args, model, loader, criterion, optimizer, device):
    model.train()
    loss_meter, acc_meter, n = 0.0, 0.0, 0
    for images, targets in tqdm(loader, desc="Train", leave=False):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits, losses = model(images)
        loss = criterion(logits, targets) + losses["kl"] * args.kl_cost
        loss.backward()
        optimizer.step()
        bsz = targets.size(0)
        loss_meter += loss.item() * bsz
        acc_meter += accuracy(logits, targets) * bsz
        n += bsz
    return loss_meter / n, acc_meter / n


@torch.no_grad()
def evaluate(args, model, loader, criterion, device, desc="Eval"):
    model.eval()
    loss_meter, acc_meter, n = 0.0, 0.0, 0
    for images, targets in tqdm(loader, desc=desc, leave=False):
        images, targets = images.to(device), targets.to(device)
        logits, losses = model(images)
        loss = criterion(logits, targets) + losses["kl"] * args.kl_cost
        prep = losses["perplexity"]
        bsz = targets.size(0)
        loss_meter += loss.item() * bsz
        acc_meter += accuracy(logits, targets) * bsz
        n += bsz
    return loss_meter / n, acc_meter / n, prep


def save_checkpoint(state, is_best, outdir):
    os.makedirs(outdir, exist_ok=True)
    torch.save(state, os.path.join(outdir, "last.pt"))
    if is_best:
        torch.save(state, os.path.join(outdir, "best.pt"))


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    epoch = ckpt.get("epoch", 0)
    best_acc = ckpt.get("best_acc", 0.0)
    print(f"Loaded checkpoint from {path} (epoch={epoch}, best_acc={best_acc:.2f})")
    return epoch, best_acc


# -------------------- main --------------------
def main():
    p = argparse.ArgumentParser()

    # Dataset and training
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "mnist"], required=True)
    p.add_argument("--data-dir", type=str, default="./data",
                   help="dataset root; MNIST-C and CIFAR-10-C are read from <data-dir>/mnist_c and <data-dir>/CIFAR-10-C")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--eval-only", action="store_true", help="Load <outdir>/<run name>/best.pt and evaluate")
    p.add_argument("--PCA", action="store_true", help="Visualize features with PCA (eval-only)")
    p.add_argument("--eval-c", action="store_true", help="Evaluate on the corrupted dataset (eval-only)")
    p.add_argument("--eigen", action="store_true", help="Plot the feature eigenspectrum (eval-only)")
    p.add_argument("--outdir", type=str, default="./checkpoints")
    p.add_argument("--seed", type=int, default=1337)

    # NIHR layer
    p.add_argument("--NIHR", action=argparse.BooleanOptionalAction, default=False, help="Use NIHR layer")
    p.add_argument('--NIHR_layer', type=int, default=4,
                   help='Insertion point: 0 stem, 1-4 after layer1-4, 5 after avgpool, 6 after fc.')
    p.add_argument('--num_pattern', type=int, default=256, help='Number of memory patterns P.')
    p.add_argument('--num_head', type=int, default=1, help='Number of heads.')
    p.add_argument('--znoise', type=float, default=0.05, help='Noise std sigma in the latent.')
    p.add_argument('--codebook_training', action=argparse.BooleanOptionalAction, default=True, help='Whether to train the memory.')
    p.add_argument('--distance_metric', type=str, default='cos', choices=['euclidean', 'cos'], help='Similarity for retrieval.')
    p.add_argument('--beta', type=float, default=10.0, help='Inverse temperature beta.')
    p.add_argument('--hop_iter', type=int, default=5, help='Number of retrieval steps T.')

    p.add_argument('--kl_cost', type=float, default=0.0, help='Weight of the sliced-Wasserstein term (0 in the paper).')
    # Retrieval timescale annealing (thesis addition, not in the paper): Delta/tau rises linearly from 0 to r_max over the
    # first half of training, so a = exp(-Delta/tau) falls from 1 (identity) to exp(-r_max); --decay none is the paper's NIHR.
    p.add_argument('--decay', type=str, default='none', choices=['none', 'anneal'])
    p.add_argument('--r_max', type=float, default=5.0)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader, num_classes = build_dataloaders(
        args.dataset, args.data_dir, args.batch_size, args.workers
    )

    model = ResNet18_NIHR(args, num_classes).to(device)
    name = f"/{args.dataset}_NIHR{args.NIHR}_L{args.NIHR_layer}_P{args.num_pattern}_B{args.beta}_T{args.hop_iter}_N{args.znoise}_KL{args.kl_cost}_D{args.decay}_seed{args.seed}"

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch, best_acc = 0, 0.0
    if args.resume and os.path.isfile(args.resume):
        start_epoch, best_acc = load_checkpoint(args.resume, model, optimizer=None if args.eval_only else optimizer, map_location=device)

    if args.eval_only:
        # Load this run's best checkpoint. decay_a is not stored in the checkpoint, so restore its final value for annealed runs.
        ckpt_path = os.path.join(args.outdir + name, "best.pt")
        load_checkpoint(ckpt_path, model, optimizer=None, map_location=device)
        if args.NIHR and args.decay == 'anneal':
            model.layer5.decay_a = float(np.exp(-args.r_max))
        test_loss, test_acc, perp = evaluate(args, model, test_loader, criterion, device, desc="Test")
        print(f"[Eval-only] Test: loss={test_loss:.4f}  acc={test_acc:.2f}  perp={perp:.2f}")
        if args.PCA:
            get_figure_latent(args, name, model, train_loader, device)
        if args.eval_c:
            evaluate_c(args, model, name, device, test_acc)
        if args.eigen:
            get_figure_eigen(args, name, model, train_loader, device)
        return

    hist = []
    for epoch in range(start_epoch, args.epochs):
        if args.NIHR and args.decay == 'anneal':
            r = args.r_max * min(1.0, epoch / (0.5 * args.epochs))
            model.layer5.decay_a = float(np.exp(-r))
        t_ep = time.time()
        train_loss, train_acc = train_one_epoch(args, model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, perp = evaluate(args, model, test_loader, criterion, device, desc="Test")

        run_dir = args.outdir + name
        is_best = test_acc > best_acc
        best_acc = max(best_acc, test_acc)
        save_checkpoint({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_acc": best_acc,
        }, is_best, run_dir)

        hist.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc, test_loss=test_loss, test_acc=test_acc,
                         perplexity=float(perp), decay_a=float(getattr(getattr(model, 'layer5', None), 'decay_a', 0.0)),
                         sec=round(time.time() - t_ep, 1)))
        json.dump(hist, open(os.path.join(run_dir, 'hist.json'), 'w'), indent=0)
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train {train_loss:.4f}/{train_acc:.2f} | "
              f"Perplexity {perp:.2f} | "
              f"Test {test_loss:.4f}/{test_acc:.2f} | Best {best_acc:.2f}")

    print(f"[Done] Best Test Acc: {best_acc:.2f}")

    # As in the paper code, the clean accuracy is the best test accuracy over epochs and the -C benchmark uses the last model.
    # final.json also keeps the last-model clean accuracy.
    cres = evaluate_c(args, model, name, device, best_acc)
    json.dump(dict(best_test_acc=best_acc, last_test_acc=test_acc, **cres), open(os.path.join(run_dir, 'final.json'), 'w'), indent=1)


if __name__ == "__main__":
    main()
