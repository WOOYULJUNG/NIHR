"""Noise-injected Hopfield retrieval with a fixed memory placed on a ring or a sphere (Appendix C of the paper).

Random queries are updated T times with z_{t+1} = C softmax(beta C^T (z_t + xi_t) / |z_t + xi_t|), xi_t ~ N(0, sigma^2 I).
The script prints the memory usage (perplexity of the argmax memory), the mean energy along the updates, and the largest
Jacobian eigenvalue magnitudes of one noise-free update at the final states; it saves a 3-D PCA of the final states.
"""
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--geometry', default='ring', choices=['ring', 'sphere', 'random'],
               help='memory on a 2-D ring (evenly spaced), on the 3-D unit sphere (uniform), or random in D dimensions')
p.add_argument('--P', type=int, default=16, help='number of memories')
p.add_argument('--beta', type=float, default=10.0)
p.add_argument('--D', type=int, default=64, help='state dimension; ring and sphere are zero-padded to D')
p.add_argument('--T', type=int, default=10, help='number of updates')
p.add_argument('--sigma', type=float, default=0.05, help='noise std per update')
p.add_argument('--n_queries', type=int, default=5000)
p.add_argument('--n_jacobian', type=int, default=10, help='final states at which the Jacobian is computed')
p.add_argument('--distance_metric', default='cos', choices=['cos', 'euclidean'])
p.add_argument('--seed', type=int, default=1)
p.add_argument('--device', default='cpu')
p.add_argument('--out', default=None, help='figure path (default geometry_<geometry>_P<P>_b<beta>.png)')
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
device = torch.device(a.device)
D, P, beta = a.D, a.P, a.beta

# ---------------- memory ----------------
if a.geometry == 'random':
    if a.distance_metric == 'cos':
        codebook = F.normalize(torch.empty(P, D).uniform_(-1, 1).to(device), p=2, dim=-1)
    else:
        codebook = torch.empty(P, D).uniform_(-0.8, 0.8).to(device)
elif a.geometry == 'ring':
    angles = torch.linspace(0, 2 * math.pi, P + 1)[:-1]
    codebook = torch.zeros(P, D).to(device)
    codebook[:, 0] = torch.cos(angles)
    codebook[:, 1] = torch.sin(angles)
    if a.distance_metric == 'cos':
        codebook = F.normalize(codebook, p=2, dim=-1)
elif a.geometry == 'sphere':
    phi = torch.acos(2 * torch.rand(P).to(device) - 1)
    theta = 2 * math.pi * torch.rand(P).to(device)
    codebook = torch.zeros(P, D).to(device)
    codebook[:, 0] = torch.sin(phi) * torch.cos(theta)
    codebook[:, 1] = torch.sin(phi) * torch.sin(theta)
    codebook[:, 2] = torch.cos(phi)
    if a.distance_metric == 'cos':
        codebook = F.normalize(codebook, p=2, dim=-1)


def hopfield_map(q):
    if a.distance_metric == 'cos':
        sim = F.normalize(q, p=2, dim=-1) @ F.normalize(codebook, p=2, dim=-1).T
    else:
        sim = -((q ** 2).sum(-1, keepdim=True) + (codebook ** 2).sum(1).unsqueeze(0) - 2 * q @ codebook.T)
    return torch.softmax(beta * sim, dim=-1) @ codebook


def energy(q):
    if a.distance_metric == 'cos':
        sim = F.normalize(q, p=2, dim=-1) @ F.normalize(codebook, p=2, dim=-1).T
        return -torch.logsumexp(beta * sim, dim=1) / beta
    qn2 = (q ** 2).sum(1, keepdim=True)
    sim = -(qn2 + (codebook ** 2).sum(1).unsqueeze(0) - 2 * q @ codebook.T)
    return 0.5 * qn2.squeeze(1) - torch.logsumexp(beta * sim, dim=1) / beta


# ---------------- noise-injected updates ----------------
queries = torch.empty(a.n_queries, D).uniform_(-1, 1).to(device)
energy_trace = []
for it in range(a.T):
    with torch.no_grad():
        energy_trace.append(energy(queries).mean().item())
        queries = hopfield_map(queries + a.sigma * torch.randn_like(queries))
with torch.no_grad():
    energy_trace.append(energy(queries).mean().item())

    sim = (F.normalize(queries, p=2, dim=-1) @ F.normalize(codebook, p=2, dim=-1).T if a.distance_metric == 'cos'
           else -((queries ** 2).sum(1, keepdim=True) + (codebook ** 2).sum(1).unsqueeze(0) - 2 * queries @ codebook.T))
    counts = torch.bincount(torch.softmax(beta * sim, dim=-1).argmax(1), minlength=P).float()
    probs = counts / counts.sum()
    perplexity = torch.exp(-(probs * torch.log(probs + 1e-10)).sum()).item()

# ---------------- Jacobian of one noise-free update at the final states ----------------
eigs = []
for i in range(a.n_jacobian):
    J = torch.autograd.functional.jacobian(lambda x: hopfield_map(x.unsqueeze(0)).squeeze(0), queries[i].clone())
    eigs.append(torch.linalg.eigvals(J).abs().sort(descending=True).values.cpu().numpy())
eigs = np.stack(eigs).astype(np.float64)

print(f'geometry {a.geometry}, P {P}, beta {beta}, D {D}, T {a.T}, sigma {a.sigma}')
print(f'perplexity of the argmax memory: {perplexity:.2f}')
print('mean energy per update:', np.round(energy_trace, 4).tolist())
print('Jacobian |lambda| mean (top 5):', np.round(eigs.mean(0)[:5], 3).tolist())
print('Jacobian |lambda| std  (top 5):', np.round(eigs.std(0)[:5], 3).tolist())

# ---------------- 3-D PCA of the final states ----------------
X = queries - queries.mean(0, keepdim=True)
evals, evecs = torch.linalg.eigh(X.T @ X / (X.shape[0] - 1))
U = evecs[:, torch.argsort(evals, descending=True)][:, :3]
Xp = (X @ U).cpu().numpy()
Cp = ((codebook - queries.mean(0, keepdim=True)) @ U).cpu().numpy()
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(1, 1, 1, projection='3d')
ax.scatter(Xp[:, 0], Xp[:, 1], Xp[:, 2], c='blue', s=8, label='final states')
ax.scatter(Cp[:, 0], Cp[:, 1], Cp[:, 2], c='red', marker='x', s=60, label='memories')
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
plt.tight_layout()
out = a.out or f'geometry_{a.geometry}_P{P}_b{beta:g}.png'
plt.savefig(out, dpi=200)
print('saved', out)
