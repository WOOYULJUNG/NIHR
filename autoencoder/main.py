"""MNIST autoencoders with and without the NIHR layer (Section 3.1 and Appendix D of the paper).

Trains AE, VAE, VQ-VAE or an autoencoder with the NIHR layer between encoder and decoder, then reports for each input
corruption the reconstruction metrics (MSE, PSNR, SSIM against the clean image) and the accuracy of a linear probe
trained on the latent codes of clean training images.
"""
import argparse
import os
import torch
import torch.nn.functional as F
from torch import nn, optim
from utils import (EVAL_FLAG_MODELS, set_seed, get_data, get_model, get_loss, apply_noise, save_metrics_to_csv,
                   get_figure_reconstructions_all, get_figure_latent, extract_latent_features)

CORRUPTIONS = [('none', 0.0),
               ('gaussian', 0.1), ('gaussian', 0.3), ('gaussian', 0.5), ('gaussian', 1.0),
               ('mask', 0.3), ('mask', 0.5), ('mask', 0.7),
               ('saltpepper', 0.1), ('saltpepper', 0.3), ('saltpepper', 0.5),
               ('block', 0.4), ('block', 0.5), ('block', 0.6), ('block', 0.7)]


def get_args():
    parser = argparse.ArgumentParser(description="MNIST autoencoders with the NIHR layer and baselines.")

    # General
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--batch_size', type=int, default=100, help='Batch size.')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of epochs.')
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (Adam).')
    parser.add_argument('--data_dir', type=str, default='./data', help='MNIST root (downloaded on first use).')
    parser.add_argument('--train_num', type=int, default=6000, help='Number of MNIST training images used.')
    parser.add_argument('--csv_name', type=str, default='test', help='Metrics go to figures/table/mnist/<csv_name>.csv.')
    parser.add_argument('--train_again', action=argparse.BooleanOptionalAction, default=True,
                        help='Train even if a checkpoint exists; with --no-train_again a saved model is loaded and only plotted.')
    parser.add_argument('--eval_train', action=argparse.BooleanOptionalAction, default=True,
                        help='Also print reconstruction metrics on the training images.')
    parser.add_argument('--capacity', action=argparse.BooleanOptionalAction, default=True,
                        help='Also report the fraction of training images recalled with per-pixel MSE below mse_threshold.')
    parser.add_argument('--mse_threshold', type=float, default=0.01, help='MSE threshold for the capacity metric.')
    parser.add_argument('--linear_prob', action=argparse.BooleanOptionalAction, default=True, help='Train and evaluate the linear probe.')
    parser.add_argument('--linear_epochs', type=int, default=500, help='Epochs of the linear probe.')
    parser.add_argument('--linear_lr', type=float, default=1e-3, help='Learning rate of the linear probe.')
    parser.add_argument('--v_pca', action=argparse.BooleanOptionalAction, default=True, help='Save the 3-D PCA of the latent codes.')

    # Model
    parser.add_argument('--model_name', type=str, default='NIHR', choices=['NIHR', 'AE', 'VAE', 'VQVAE'])
    parser.add_argument('--feature_dim', type=int, default=32, help='Base channel width F of the encoder and decoder.')
    parser.add_argument('--code_dim', type=int, default=10, help='Latent dimension d (per head).')
    parser.add_argument('--num_head', type=int, default=1, help='Number of heads.')
    parser.add_argument('--num_pattern', type=int, default=256, help='Memory size P (codebook size for VQ-VAE).')
    parser.add_argument('--znoise', type=float, default=0.05, help='Latent noise std sigma during training.')
    parser.add_argument('--beta', type=float, default=10.0, help='Inverse temperature beta.')
    parser.add_argument('--hop_iter', type=int, default=5, help='Number of retrieval steps T.')
    parser.add_argument('--distance_metric', type=str, default='cos', choices=['euclidean', 'cos'], help='Similarity for retrieval.')
    parser.add_argument('--codebook_training', action=argparse.BooleanOptionalAction, default=True, help='Whether to train the memory.')
    parser.add_argument('--kl_cost', type=float, default=0.001,
                        help='Weight of the KL term (VAE) or the sliced-Wasserstein term (NIHR); the default is replaced by 1.0.')
    parser.add_argument('--al_cost', type=float, default=0.0, help='Weight of the VQ loss (set to 1.0 for VQ-VAE).')
    parser.add_argument('--decay_step', type=int, default=0, help='Epoch after which the NIHR auxiliary term is switched off (0: epochs // 2).')

    args = parser.parse_args()
    if args.model_name == 'NIHR':
        if args.kl_cost == 0.001:
            args.kl_cost = 1.0
        if args.decay_step == 0:
            args.decay_step = args.epochs // 2
    elif args.model_name == 'VQVAE':
        args.al_cost = 1.0
    elif args.model_name == 'VAE':
        args.kl_cost = 1.0
    args.latent_dim = args.code_dim
    return args


def forward(args, model, x):
    return model(x, eval=True) if args.model_name in EVAL_FLAG_MODELS else model(x)


def train(args, train_loader, model, epoch, optimizer, loss_function):
    model.train()
    train_loss = 0
    for img_x, img_y, _ in train_loader:
        img_x = img_x.to(args.device)
        img_y = img_y.to(args.device)
        optimizer.zero_grad()
        recon_batch, _, loss_dict = model(img_x)
        loss, log_parts = get_loss(args, recon_batch, img_y, loss_dict, epoch, loss_function)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)
    if epoch % max(1, args.epochs // 100) == 0:
        print(f'Train Epoch: {epoch} | ' + ' | '.join(log_parts))
    return model


def test(args, test_loader, model, epoch, loss_function):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for data, _, _ in test_loader:
            data = data.to(args.device)
            recon_batch, _, _ = forward(args, model, data)
            test_loss += loss_function(recon_batch, data).item()
    test_loss /= len(test_loader)
    if epoch % max(1, args.epochs // 100) == 0:
        print(f'Test set loss: {test_loss:.4f}')


def evaluate(args, name, loader, model, noise_type, noise_ratio=0.05, train=False):
    """Reconstruct clean and corrupted inputs; return MSE, PSNR and SSIM of the corrupted-input reconstructions."""
    model.eval()
    reconstructions, originals = [], []
    noisy_reconstructions, noisy_originals = [], []
    with torch.no_grad():
        for data, _, _ in loader:
            data = data.to(args.device)
            recon, _, _ = forward(args, model, data)
            reconstructions.append(recon)
            originals.append(data)

            data_noisy = apply_noise(data, noise_type=noise_type, noise_std=noise_ratio, mask_ratio=noise_ratio)
            recon_noisy, _, _ = forward(args, model, data_noisy)
            noisy_reconstructions.append(recon_noisy)
            noisy_originals.append(data_noisy)

    return get_figure_reconstructions_all(args, name, noise_type, noise_ratio, reconstructions, originals,
                                          noisy_reconstructions, noisy_originals, train)


def train_linear_probe(args, model, train_loader):
    """Linear classifier on the latent codes of the clean training images (encoder frozen)."""
    model.eval()
    z_train, label_train = extract_latent_features(args, model, train_loader, args.device, noise_type=None, noise_ratio=0.0)
    num_classes = int(label_train.max()) + 1
    clf = nn.Linear(z_train.shape[1], num_classes).to(args.device)
    opt = optim.Adam(clf.parameters(), lr=args.linear_lr)

    clf.train()
    for epoch in range(args.linear_epochs):
        for idx in range(0, len(z_train), args.batch_size):
            z_batch = z_train[idx:idx + args.batch_size]
            label_batch = label_train[idx:idx + args.batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(clf(z_batch), label_batch)
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            print(f"Linear Probe Epoch {epoch}/{args.linear_epochs}, Loss: {loss.item():.4f}")
    return clf


def eval_linear_probe(args, test_loader, model, clf, noise_type, noise_ratio=0.05):
    clf.eval()
    model.eval()
    z_test, label_test = extract_latent_features(args, model, test_loader, args.device, noise_type, noise_ratio)
    acc = (clf(z_test).argmax(dim=1) == label_test).float().mean().item()
    print(f'Accuracy : {acc:.4f}')
    return acc


def eval_capacity(args, train_loader, model, noise_type, noise_ratio=0.05):
    """Fraction of training images whose reconstruction from the corrupted input has per-pixel MSE below mse_threshold."""
    model.eval()
    correct_total, sample_total = 0, 0
    with torch.no_grad():
        for data, *_ in train_loader:
            data = data.to(args.device)
            data_noisy = apply_noise(data, noise_type=noise_type, noise_std=noise_ratio, mask_ratio=noise_ratio)
            recon_noisy, _, _ = forward(args, model, data_noisy)
            mse_values = ((recon_noisy.reshape(recon_noisy.size(0), -1) - data.reshape(data.size(0), -1)) ** 2).mean(dim=1)
            correct_total += (mse_values < args.mse_threshold).sum().item()
            sample_total += data.size(0)
    capacity = correct_total / sample_total if sample_total > 0 else float('nan')
    print(f"Capacity: {correct_total}/{sample_total} ({capacity:.4f})")
    return capacity


if __name__ == "__main__":
    args = get_args()
    print(args)
    set_seed(args.seed)
    train_loader, test_loader = get_data(args.data_dir, args.batch_size, args.train_num)
    model = get_model(args)

    if args.model_name == 'NIHR':
        name = (f'dis{args.distance_metric}_C{args.code_dim}_H{args.num_head}_P{args.num_pattern}_B{args.beta}_I{args.hop_iter}'
                f'_zn{args.znoise}_e{args.epochs}_kl{args.kl_cost}_num{args.train_num}_seed{args.seed}')
    elif args.model_name == 'VQVAE':
        name = f'L{args.latent_dim}_H{args.num_head}_P{args.num_pattern}_e{args.epochs}_num{args.train_num}_seed{args.seed}'
    else:
        name = f'L{args.latent_dim}_H{args.num_head}_e{args.epochs}_num{args.train_num}_seed{args.seed}'

    save_model_dir = f'pt/mnist_{args.model_name}'
    os.makedirs(save_model_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_model_dir, f'{name}_final.pth')
    print(f"Checkpoint path: {checkpoint_path}")
    if os.path.isfile(checkpoint_path) and not args.train_again:
        model.load_state_dict(torch.load(checkpoint_path, map_location=args.device))
        print(f"Loaded checkpoint from {checkpoint_path}; skipping training and evaluation.")
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        loss_function = nn.BCELoss(reduction='sum')

        print(f"\n==== {args.model_name}: training ====")
        for epoch in range(0, args.epochs):
            model = train(args, train_loader, model, epoch, optimizer, loss_function)
            test(args, test_loader, model, epoch, loss_function)

        if args.linear_prob:
            print(f"\n==== {args.model_name}: linear probe ====")
            clf = train_linear_probe(args, model, train_loader)

        print(f"\n==== {args.model_name}: evaluation ====")
        for noise_type, ratio in CORRUPTIONS:
            print(f"\n==== {args.model_name} {noise_type} {ratio} ====")
            print('test set')
            metrics = evaluate(args, name, test_loader, model, noise_type, noise_ratio=ratio)
            if args.eval_train:
                print('training set')
                evaluate(args, name, train_loader, model, noise_type, noise_ratio=ratio, train=True)
            acc = eval_linear_probe(args, test_loader, model, clf, noise_type, noise_ratio=ratio) if args.linear_prob else None
            capacity = eval_capacity(args, train_loader, model, noise_type, noise_ratio=ratio) if args.capacity else None
            save_metrics_to_csv(args.csv_name, args.model_name, name, metrics, acc, capacity, noise_type, noise_ratio=ratio)

        torch.save(model.state_dict(), checkpoint_path)
        print(f"Model saved to {checkpoint_path}")

    if args.v_pca:
        get_figure_latent(args, name, model, train_loader)
