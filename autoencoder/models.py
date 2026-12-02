import torch
import torch.nn as nn
import torch.nn.functional as F


# =================================== NIHR layer ===================================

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
            losses.append(F.mse_loss(z_proj, target, reduction='sum'))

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
        z_0 = z_0.view(-1, self.num_head, self.code_dim)
        z_0 = F.tanh(z_0)

        zs = [z_0]
        sims = []
        for _ in range(self.hop_iter):
            z, codebook, sim = self.hopfield(zs[-1], eval)
            zs.append(z)
            sims.append(sim)

        if self.kl_cost == 0.0:
            kl_loss = 0.0
        else:
            kl_loss = self.wasserstein_loss(sims[-1])
        perplexity = self.compute_perplexity(sims[-1])

        z_out = zs[-1].reshape(-1, self.code_dim * self.num_head)
        return z_out, {'kl': kl_loss, 'perplexity': perplexity}


# =================================== MNIST autoencoders ===================================

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z):
        z_flat = z.view(-1, self.embedding_dim)                     # (B,D)

        # squared L2 distance to each embedding
        dist = torch.sum(z_flat ** 2, dim=1, keepdim=True) \
            - 2 * torch.matmul(z_flat, self.embedding.weight.T) \
            + torch.sum(self.embedding.weight.T ** 2, dim=0, keepdim=True)

        encoding_indices = torch.argmin(dist, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).type(z.dtype)
        quantized = torch.matmul(encodings, self.embedding.weight).view(z.shape)

        commitment_loss = F.mse_loss(quantized.detach(), z, reduction='sum')
        codebook_loss = F.mse_loss(quantized, z.detach(), reduction='sum')
        loss = codebook_loss + self.commitment_cost * commitment_loss

        quantized = z + (quantized - z).detach()                    # straight-through estimator

        avg_probs = encodings.mean(dim=0)
        entropy = -(avg_probs * torch.log(avg_probs + 1e-10)).sum()
        perplexity = torch.exp(entropy)

        return quantized, loss, perplexity


class MNISTConvEncoder(nn.Module):
    def __init__(self, latent_dim, feature_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(1, feature_dim, 3, 2, 1)
        self.conv2 = nn.Conv2d(feature_dim, feature_dim * 2, 3, 2, 1)
        self.conv3 = nn.Conv2d(feature_dim * 2, feature_dim * 4, 3, 2, 1)
        self.linear = nn.Linear(feature_dim * 4 * 4 * 4, latent_dim)

    def forward(self, x):
        x = torch.relu(self.conv1(x))       # (B, F, 14, 14)
        x = torch.relu(self.conv2(x))       # (B, 2F, 7, 7)
        x = torch.relu(self.conv3(x))       # (B, 4F, 4, 4)
        x = x.view(x.size(0), -1)
        return self.linear(x)


class MNISTConvDecoder(nn.Module):
    """Restores spatial sizes 4 -> 7 -> 14 -> 28."""

    def __init__(self, latent_dim, feature_dim):
        super().__init__()
        self.f = feature_dim
        self.fc = nn.Linear(latent_dim, feature_dim * 4 * 4 * 4)
        self.upsample1 = nn.Upsample(size=7, mode='nearest')
        self.conv3 = nn.Conv2d(feature_dim * 4, feature_dim * 2, 3, padding=1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv2 = nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1)
        self.upsample3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(feature_dim, 1, 3, padding=1)

    def forward(self, z):
        x = self.fc(z).view(z.size(0), self.f * 4, 4, 4)
        x = torch.relu(self.conv3(self.upsample1(x)))   # (B, 2F, 7, 7)
        x = torch.relu(self.conv2(self.upsample2(x)))   # (B, F, 14, 14)
        x = torch.sigmoid(self.conv1(self.upsample3(x)))  # (B, 1, 28, 28)
        return x


class MNISTConvAE(nn.Module):
    def __init__(self, feature_dim, latent_dim):
        super().__init__()
        self.encoder = MNISTConvEncoder(latent_dim, feature_dim)
        self.decoder = MNISTConvDecoder(latent_dim, feature_dim)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z, None


class MNISTConvVAE(nn.Module):
    def __init__(self, feature_dim, latent_dim):
        super().__init__()
        self.encoder = MNISTConvEncoder(latent_dim * 2, feature_dim)
        self.decoder = MNISTConvDecoder(latent_dim, feature_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def kl_loss(self, mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    def forward(self, x, eval=False):
        mu, logvar = torch.chunk(self.encoder(x), 2, dim=1)
        z = self.reparameterize(mu, logvar)
        if eval:
            z = mu
        return self.decoder(z), mu, {'kl': self.kl_loss(mu, logvar)}


class MNISTConvVQVAE(nn.Module):
    """Single-head VQ-VAE: the whole code vector (latent_dim * num_embeddings values) is matched to one of num_embeddings codes."""

    def __init__(self, feature_dim, latent_dim, num_embeddings=128, commitment_cost=0.25):
        super().__init__()
        latent_dim = latent_dim * num_embeddings
        self.encoder = MNISTConvEncoder(latent_dim, feature_dim)
        self.decoder = MNISTConvDecoder(latent_dim, feature_dim)
        self.quantizer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost)

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, vq_loss, perplexity = self.quantizer(z_e)
        return self.decoder(z_q), z_q, {'align': vq_loss, 'perplexity': perplexity}


class MNISTConvNIHR(nn.Module):
    """Encoder, NIHR layer on the latent code, decoder."""

    def __init__(self, args):
        super().__init__()
        code_dim = args.code_dim * args.num_head
        print("code_dim:", code_dim)
        print("feature_dim:", args.feature_dim)
        latent_dim = args.latent_dim * args.num_head
        self.encoder = MNISTConvEncoder(code_dim, args.feature_dim)
        self.decoder = MNISTConvDecoder(latent_dim, args.feature_dim)
        self.mh_update = MH_update(args)

    def forward(self, x, eval=False):
        z = self.encoder(x)
        z_refined, loss_dict = self.mh_update(z, eval)
        return self.decoder(z_refined), z_refined, loss_dict
