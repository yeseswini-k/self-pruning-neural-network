import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np

# ── PrunableLinear ────────────────────────────────────────────────────────────
class PrunableLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight      = nn.Parameter(torch.randn(out_f, in_f) * 0.01)
        self.bias        = nn.Parameter(torch.zeros(out_f))
        self.gate_scores = nn.Parameter(torch.randn(out_f, in_f) * 0.1 - 1)  # FIXED

    def forward(self, x):
        gates = torch.sigmoid(2 * self.gate_scores)  # FIXED
        return F.linear(x, self.weight * gates, self.bias)

    def gates(self):
        return torch.sigmoid(2 * self.gate_scores)

# ── Model ─────────────────────────────────────────────────────────────────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(32*32*3, 256)
        self.fc2 = PrunableLinear(256, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x.view(x.size(0), -1)))
        return self.fc2(x)

    def all_gates(self):
        return [self.fc1.gates(), self.fc2.gates()]

# ── Data ──────────────────────────────────────────────────────────────────────
def get_loaders(n_train=3000, n_test=600):
    tf = T.Compose([T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)])
    tr = torchvision.datasets.CIFAR10('./data', train=True,  download=True, transform=tf)
    te = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=tf)
    return (DataLoader(Subset(tr, range(n_train)), batch_size=64, shuffle=True),
            DataLoader(Subset(te, range(n_test)),  batch_size=128))

# ── Train / Eval ──────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, lam):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        ce = F.cross_entropy(model(xb), yb)
        sparsity_loss = sum(torch.mean(g) for g in model.all_gates())
        (ce + lam * sparsity_loss).backward()
        opt.step()

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += yb.size(0)
    all_g    = torch.cat([g.flatten() for g in model.all_gates()])
    sparsity = (all_g < 0.1).float().mean().item() * 100
    return correct / total * 100, sparsity, all_g.detach().cpu().numpy()

# ── Run experiments ───────────────────────────────────────────────────────────
lambdas = [0.0005, 0.001, 0.005]  # FIXED
results = []
train_loader, test_loader = get_loaders()

print("\n" + "="*46)
print(f"  {'Lambda':>10}  {'Accuracy (%)':>13}  {'Sparsity (%)':>13}")
print("="*46)

for lam in lambdas:
    model = Net()
    opt   = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(3):
        train_epoch(model, train_loader, opt, lam)
    acc, spar, gate_vals = evaluate(model, test_loader)
    results.append((lam, acc, spar, gate_vals))
    print(f"  {lam:>10.4f}  {acc:>13.2f}  {spar:>13.2f}")

print("="*46 + "\n")

# ── Plotting ──────────────────────────────────────────────────────────────────
lams       = [r[0] for r in results]
accs       = [r[1] for r in results]
spars      = [r[2] for r in results]
x          = np.arange(len(lams))
lam_labels = [str(l) for l in lams]
colors     = ['#6366f1', '#f59e0b', '#10b981']

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Self-Pruning Neural Network — CIFAR-10", fontsize=14, fontweight='bold', y=1.01)
fig.patch.set_facecolor('#f7f9fc')

# Line graph
ax = axes[0]
ax.set_facecolor('#f0f4fa')
ax.plot(lam_labels, accs, 'o-', color='#2563eb', lw=2, ms=7, label='Accuracy (%)')
ax.plot(lam_labels, spars, 's--', color='#dc2626', lw=2, ms=7, label='Sparsity (%)')
ax.set_title('Accuracy & Sparsity vs λ', fontweight='bold')
ax.set_xlabel('Lambda (λ)'); ax.set_ylabel('Percentage (%)')
ax.legend(); ax.grid(True, alpha=0.4); ax.set_ylim(0, 100)

# Bar chart
ax = axes[1]
ax.set_facecolor('#f0f4fa')
w = 0.35
bars1 = ax.bar(x - w/2, accs, w, label='Accuracy (%)', color='#3b82f6', alpha=0.85)
bars2 = ax.bar(x + w/2, spars, w, label='Sparsity (%)', color='#ef4444', alpha=0.85)
for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
            f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)
ax.set_title('Accuracy vs Sparsity per λ', fontweight='bold')
ax.set_xlabel('Lambda (λ)'); ax.set_ylabel('Percentage (%)')
ax.set_xticks(x); ax.set_xticklabels(lam_labels)
ax.legend(); ax.grid(axis='y', alpha=0.4); ax.set_ylim(0, 110)

# Table
ax = axes[2]
ax.axis('off')
ax.set_title('Results Summary', fontweight='bold', pad=12)
col_labels = ['Lambda (λ)', 'Accuracy (%)', 'Sparsity (%)']
cell_data  = [[str(r[0]), f'{r[1]:.2f}', f'{r[2]:.2f}'] for r in results]
table = ax.table(cellText=cell_data, colLabels=col_labels, loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1.2, 2.0)

# Histogram
ax = axes[3]
ax.set_facecolor('#f0f4fa')
for i, r in enumerate(results):
    ax.hist(r[3], bins=50, alpha=0.6, color=colors[i], label=f'λ={r[0]}', density=True)
ax.axvline(x=0.1, color='black', lw=1.5, linestyle='--', label='Threshold (0.1)')
ax.set_title('Gate Value Distribution', fontweight='bold')
ax.set_xlabel('Gate Value'); ax.set_ylabel('Density')
ax.legend(fontsize=8); ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('pruning_results.png', dpi=150, bbox_inches='tight')
plt.show()