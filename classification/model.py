import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class Hopfield(nn.Module):
    """One noise-injected Hopfield retrieval step over a learnable memory (codebook)."""

    def __init__(self, args):
        super().__init__()
        self.num_pattern = args.num_pattern
        self.num_head = args.num_head
        self.emb_dim = args.code_dim
        self.znoise = args.znoise
        self.beta = args.beta
        self.distance_metric = args.distance_metric
        print('Distance metric:', self.distance_metric)

        cb = self.codebook_geometry(args)
        self.codebook = nn.Parameter(cb, requires_grad=True)

    def codebook_geometry(self, args):
        codebooks = []
        for h in range(self.num_head):
            P = self.num_pattern
            if self.distance_metric == 'euclidean':
                cb = torch.empty(P, self.emb_dim).uniform_(-0.8, 0.8)
            elif self.distance_metric == 'cos':
                cb = torch.empty(P, self.emb_dim).uniform_(-1, 1)
                cb = F.normalize(cb, p=2, dim=-1)
            codebooks.append(cb.unsqueeze(1))
        return torch.cat(codebooks, dim=1)                          # (P,H,D)

    def forward(self, q, eval=False):
        if not eval:
            q = q + self.znoise * torch.randn_like(q)

        cb_exp = self.codebook.permute(1, 0, 2)                     # (H,P,D)
        q_exp = q.permute(1, 0, 2)                                  # (H,B,D)

        if self.distance_metric == 'euclidean':
            q_norm2 = (q_exp ** 2).sum(dim=-1, keepdim=True)        # (H,B,1)
            cb_norm2 = (cb_exp ** 2).sum(dim=-1).unsqueeze(1)       # (H,1,P)
            dot = torch.einsum('hbd,hpd->hbp', q_exp, cb_exp)       # (H,B,P)
            sim = -(q_norm2 + cb_norm2 - 2.0 * dot)                 # -|q - p|^2
            sim = sim.permute(1, 0, 2)
            alpha = F.softmax(self.beta * sim, dim=-1)              # (B,H,P)
            z = torch.einsum('bhp,hpd->bhd', alpha, cb_exp)         # (B,H,D)

        elif self.distance_metric == 'cos':
            q_norm = F.normalize(q_exp, p=2, dim=-1)
            cb_norm = F.normalize(cb_exp, p=2, dim=-1)
            sim = torch.einsum('hbd,hpd->hbp', q_norm, cb_norm)
            sim = sim.permute(1, 0, 2)
            alpha = F.softmax(self.beta * sim, dim=-1)
            z = torch.einsum('bhp,hpd->bhd', alpha, cb_exp)

        return z, self.codebook, sim


class MH_update(nn.Module):
    """The NIHR layer: tanh, then hop_iter noise-injected Hopfield steps."""

    def __init__(self, args):
        super().__init__()

        print("Number of patterns:", args.num_pattern)
        self.num_head = args.num_head
        self.code_dim = args.code_dim
        print("dimension per head:", self.code_dim)
        print("Number of heads:", self.num_head)
        self.beta = args.beta
        self.hop_iter = args.hop_iter
        print("Hop iteration:", self.hop_iter)
        print("Beta:", self.beta)
        print("Noise:", args.znoise)
        print("Codebook training:", args.codebook_training)
        self.distance_metric = args.distance_metric
        self.kl_cost = args.kl_cost

        self.hopfield = Hopfield(args)
        self.decay_a = 0.0  # set by train.py each epoch when --decay anneal

        if not args.codebook_training:
            self.hopfield.codebook.requires_grad = False

    def wasserstein_loss(self, z_0, num_projections=128):
        """Sliced-Wasserstein distance between the similarity scores and a uniform distribution on [-1, 1]."""
        B, H, D = z_0.shape
        device = z_0.device

        losses = []
        for h in range(H):
            z_h = z_0[:, h, :]                                      # (B,D)
            proj = torch.randn(num_projections, D, device=device)
            proj = F.normalize(proj, dim=1)
            z_proj = torch.sort(z_h @ proj.T, dim=0)[0]
            target = torch.empty_like(z_proj).uniform_(-1, 1)
            target = torch.sort(target, dim=0)[0]
            losses.append(F.mse_loss(z_proj, target, reduction='mean'))

        return torch.stack(losses).mean()

    def compute_perplexity(self, sim):
        """Perplexity of the argmax memory over the batch (memory usage)."""
        alpha = F.softmax(self.beta * sim, dim=-1)                  # (B,H,P)
        B, H, P = alpha.shape
        perplexities = []
        for h in range(H):
            topk = alpha[:, h, :].argmax(dim=-1)
            counts = F.one_hot(topk, num_classes=P).float().sum(dim=0)
            probs = counts / counts.sum()
            entropy = -(probs * torch.log(probs + 1e-10)).sum()
            perplexities.append(torch.exp(entropy))
        return torch.stack(perplexities).mean()

    def forward(self, z_0, eval=False):
        z_0 = z_0.reshape(-1, self.num_head, self.code_dim)
        z_0 = F.tanh(z_0)

        zs = [z_0]
        sims = []
        for _ in range(self.hop_iter):
            z, codebook, sim = self.hopfield(zs[-1], eval)
            # Optional retrieval-timescale decay (thesis addition): z_{t+1} = a z_t + (1 - a) C softmax(beta C^T z_hat_t),
            # a = exp(-Delta/tau); a = 0 is the NIHR update of the paper.
            if self.decay_a > 0.0:
                z = self.decay_a * zs[-1] + (1.0 - self.decay_a) * z
            zs.append(z)
            sims.append(sim)

        if self.kl_cost == 0.0:
            kl_loss = 0.0
        else:
            kl_loss = self.wasserstein_loss(sims[-1])
        perplexity = self.compute_perplexity(sims[-1])

        z_out = zs[-1].reshape(-1, self.code_dim * self.num_head)
        return z_out, {'kl': kl_loss, 'perplexity': perplexity}


# Feature dimension at each insertion point: 0 stem, 1-4 after layer1-4, 5 after avgpool, 6 after fc.
NIHR_CODE_DIMS = [64, 64, 128, 256, 512, 512, 10]


class ResNet18_NIHR(nn.Module):
    """CIFAR-style ResNet-18 (3x3 stem, no maxpool) with an optional NIHR layer after stage NIHR_layer."""

    def __init__(self, args, num_classes: int):
        super().__init__()
        base = resnet18(weights=None, num_classes=num_classes)

        # 3x3 stem without maxpool for 32x32 (CIFAR) and 28x28 (MNIST) inputs
        if args.dataset in ['cifar10', 'cifar100']:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        elif args.dataset == 'mnist':
            self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = nn.Identity()

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.NIHR = args.NIHR
        self.NIHR_layer = args.NIHR_layer
        args.code_dim = NIHR_CODE_DIMS[self.NIHR_layer]

        if self.NIHR:
            self.layer5 = MH_update(args)  # the NIHR layer (name kept for checkpoint compatibility)
            self.code_dim = args.code_dim

        self.avgpool = base.avgpool
        self.fc = base.fc

    def _nihr_on_map(self, x):
        """Apply the NIHR layer to every spatial position of a feature map (B,C,H,W)."""
        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape
        x = x.reshape(-1, self.code_dim)
        x, losses = self.layer5(x)
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x, losses

    def forward(self, x):
        losses = {'kl': 0.0, 'perplexity': 0.0}
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for i, layer in enumerate([None, self.layer1, self.layer2, self.layer3, self.layer4]):
            if layer is not None:
                x = layer(x)
            if self.NIHR and self.NIHR_layer == i:
                x, losses = self._nihr_on_map(x)

        x = self.avgpool(x)
        if self.NIHR and self.NIHR_layer == 5:
            x, losses = self.layer5(x)

        x = torch.flatten(x, 1)
        x = self.fc(x)
        if self.NIHR and self.NIHR_layer == 6:
            x, losses = self.layer5(x)

        return x, losses
