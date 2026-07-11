"""Reference models and the adapter contract.

Diagnostics talk to models through two methods:
    model.next_dist(ctx_batch) -> (B, vocab) probabilities, ctx (B, W) int64
    model.n_params             -> int
Any HuggingFace causal LM is adapted in ~10 lines (see README)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyTransformer(nn.Module):
    def __init__(self, d, vocab=2, w=16):
        super().__init__()
        self.w = w
        self.emb = nn.Embedding(vocab, d); self.pos = nn.Parameter(torch.zeros(w, d))
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.ReLU(), nn.Linear(4*d, d))
        self.head = nn.Linear(d, vocab); self.d = d

    def forward(self, x, all_pos=False):
        T = x.size(1)
        h = self.emb(x) + self.pos[None, :T, :]
        a = self.ln1(h)
        q, k, v = self.q(a), self.k(a), self.v(a)
        att = (q @ k.transpose(1, 2)) / math.sqrt(self.d)
        att = att.masked_fill(torch.triu(torch.ones(T, T), 1).bool(), float('-inf')).softmax(-1)
        h = h + self.o(att @ v); h = h + self.mlp(self.ln2(h))
        return self.head(h) if all_pos else self.head(h[:, -1, :])

    @torch.no_grad()
    def next_dist(self, ctx):
        return F.softmax(self(torch.as_tensor(ctx, dtype=torch.long)), -1).numpy()

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

def train_transformer(d, toks, vocab=2, w=16, epochs=6, bs=256, lr=5e-3, stride=4, seed=0):
    torch.manual_seed(seed)
    m = TinyTransformer(d, vocab, w)
    starts = np.arange((len(toks) - w - 1) // stride) * stride
    X = torch.from_numpy(np.stack([toks[s:s+w] for s in starts]))
    Y = torch.from_numpy(np.stack([toks[s+1:s+w+1] for s in starts]))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*(len(starts)//bs + 1))
    for _ in range(epochs):
        perm = torch.randperm(len(starts))
        for i in range(0, len(starts), bs):
            idx = perm[i:i+bs]
            loss = F.cross_entropy(m(X[idx], all_pos=True).reshape(-1, vocab), Y[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m

class NGramTable:
    """Order-k table (conditions on k tokens, size vocab^(k+1))."""
    def __init__(self, toks, k, vocab=2):
        self.k, self.vocab = k, vocab
        counts = np.zeros((vocab**k, vocab))
        ctx, mask = 0, vocab**k
        for i in range(k, len(toks)):
            counts[ctx, toks[i]] += 1
            ctx = (ctx * vocab + int(toks[i])) % mask
        tot = counts.sum(1, keepdims=True)
        self.p = np.where(tot > 0, counts / np.maximum(tot, 1), 1.0 / vocab)
        self.n_params = vocab**(k+1)

    def next_dist(self, ctx):
        ctx = np.asarray(ctx)
        idx = np.zeros(len(ctx), dtype=np.int64)
        for j in range(self.k):
            idx = idx * self.vocab + ctx[:, -self.k + j]
        return self.p[idx]

class StateMachine:
    """Even-process machine fitted from data: the state-carrying baseline."""
    def __init__(self, toks):
        s = 0; cE = [0, 0]; cO = [0, 0]
        for x in toks:
            (cE if s == 0 else cO)[x] += 1
            if s == 0: s = 1 if x == 1 else 0
            else: s = 0
        self.pE1 = cE[1] / sum(cE); self.pO1 = cO[1] / sum(cO)
        self.n_params = 3
