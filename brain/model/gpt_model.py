"""gpt_model.py — a real GPT-2 architecture in PyTorch, with modern upgrades.

The base is the same architecture real LLMs use: token embeddings, N
transformer blocks (LayerNorm -> causal multi-head self-attention -> residual,
LayerNorm -> MLP -> residual), a final LayerNorm and an LM head. Written so
the identical model trains at a few M params on this laptop AND at 100M+ on a
GPU.

Modern upgrades (each opt-in via the config, and auto-saved/restored with the
checkpoint so old models keep working):

  * rope       Rotary Position Embeddings — relative positional info in Q/K.
               Replaces the learned position table, generalises to longer
               sequences and trains slightly better per step.
  * n_kv_heads Grouped-Query Attention — share K/V across groups of Q heads.
               Less memory/compute per token, barely any quality loss.
  * moe        Mixture of Experts — n_expert MLPs and a learned top-k router;
               each token uses only k of the experts, so the model gets a lot
               more capacity for roughly the same per-token compute. Big win
               on CPU.

Run the model on CPU or GPU; it picks the device automatically.
"""

import math

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256          # max context length (tokens)
    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256              # width of the residual stream
    dropout: float = 0.0
    # --- modern upgrades (0 / False = off) ---
    rope: bool = False             # rotary position embeddings
    n_kv_heads: int = 0            # grouped-query attention; 0 = n_head (MHA)
    moe: bool = False              # mixture-of-experts MLPs
    n_expert: int = 0              # number of experts when moe=True
    n_expert_used: int = 0         # top-k experts per token (0 = 2 default)


# ---- rotary position embeddings (RoPE) -----------------------------------

def _rope_cache(dim, block_size, device, dtype):
    """Precompute cos/sin tables once per (head_dim, block_size)."""
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim)
    )
    t = torch.arange(block_size, device=device).float()
    freqs = torch.outer(t, inv_freq)                     # (T, dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(q, k, cos, sin):
    """Rotate (B,nh,T,dh) q and k in place; cos/sin shaped (T, dh/2)."""
    dh = q.size(-1)
    c = cos[: q.size(-2)]                  # (T, dh/2)
    s = sin[: q.size(-2)]
    # interleave so the last dim is [x0,y0, x1,y1, ...]
    q2 = q.view(*q.shape[:-1], dh // 2, 2)
    k2 = k.view(*k.shape[:-1], dh // 2, 2)
    x, y = q2[..., 0], q2[..., 1]
    kx, ky = k2[..., 0], k2[..., 1]
    qr = torch.stack((x * c - y * s, x * s + y * c), dim=-1)
    kr = torch.stack((kx * c - ky * s, kx * s + ky * c), dim=-1)
    return qr.flatten(-2), kr.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv = cfg.n_kv_heads if cfg.n_kv_heads else cfg.n_head
        assert cfg.n_head % self.n_kv == 0, "n_head must divide n_kv_heads"
        self.n_rep = cfg.n_head // self.n_kv          # Q heads per KV head
        self.head_dim = cfg.n_embd // cfg.n_head
        if cfg.rope:
            cos, sin = _rope_cache(self.head_dim, cfg.block_size,
                                   torch.empty(0).device, torch.float32)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        # fused QKV projection (Q for n_head, KV for the shared n_kv heads)
        qdim = cfg.n_embd
        kvdim = self.n_kv * self.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, qdim + 2 * kvdim, bias=True)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=True)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1, 1, cfg.block_size, cfg.block_size),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split([C, self.n_kv * self.head_dim,
                                        self.n_kv * self.head_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        if self.cfg.rope:
            q, k = apply_rope(q, k, self.rope_cos, self.rope_sin)
        # grouped-query attention: repeat K/V to the number of Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v                                   # B,nh,T,dh
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=True)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=True)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = nn.functional.gelu(x)
        return self.drop(self.c_proj(x))


class SparseMoE(nn.Module):
    """Mixture of n_expert MLPs with a learned top-k gating router.

    Every token's hidden state is scored by the router, the top-k experts are
    picked per token, and their outputs are combined weighted by the router
    softmax. Each expert is a dense MLP, so total capacity grows n_expert-fold
    while per-token FLOPs grow only roughly k/n_expert + router cost.

    An auxiliary load-balancing loss nudges utilisation toward uniform so the
    router does not collapse onto a single expert.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_expert = cfg.n_expert
        self.k = cfg.n_expert_used if cfg.n_expert_used else 2
        self.k = min(self.k, self.n_expert)
        self.gate = nn.Linear(cfg.n_embd, self.n_expert, bias=False)
        self.experts = nn.ModuleList([MLP(cfg) for _ in range(self.n_expert)])
        self.load_balance_weight = 0.01
        self.last_balance_loss = 0.0

    def forward(self, x):
        B, T, C = x.shape
        xf = x.view(-1, C)                          # (B*T, C)
        logits = self.gate(xf)                      # (B*T, E)
        weights = torch.softmax(logits, dim=-1)
        topk_w, topk_i = torch.topk(weights, self.k, dim=-1)
        # softmax over only the selected expert logits (re-normalised)
        chosen = torch.gather(logits, 1, topk_i)
        topk_w = torch.softmax(chosen, dim=-1).type_as(x)
        out = xf.new_zeros(B * T, C)
        for j in range(self.k):
            idx = topk_i[:, j]                      # expert id per token
            w = topk_w[:, j]                        # weight per token
            for eid in range(self.n_expert):
                mask = idx == eid
                if mask.any():
                    out[mask] += self.experts[eid](xf[mask]) \
                        * w[mask].unsqueeze(-1)
        out = out.view(B, T, C)
        # load-balancing auxiliary loss: -sum(P * mean(gate prob))
        if self.training:
            frac = topk_i.new_zeros(self.n_expert)
            frac.scatter_add_(0, topk_i.flatten(),
                              topk_i.new_ones(topk_i.numel()))
            frac = frac / (B * T * self.k)          # expert usage fraction
            mean_prob = weights.mean(dim=0)         # softmax mean
            self.last_balance_loss = self.load_balance_weight \
                * self.n_expert * float((frac * mean_prob).sum())
        return out


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = SparseMoE(cfg) if cfg.moe else MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = (
            nn.Embedding(cfg.block_size, cfg.n_embd) if not cfg.rope else None
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # GPT-2 style weight init
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters()
                   if not trainable_only or p.requires_grad)

    def forward(self, idx, targets=None, return_hiddens=False):
        """idx: (B, T) token ids. Returns logits and, if targets given, loss.
        With return_hiddens, a 3-tuple whose last element is the final hidden
        state (B, T, n_embd) — used for memory-brain retrieval."""
        B, T = idx.shape
        assert T <= self.cfg.block_size
        tok = self.token_embedding(idx)
        x = tok
        if self.position_embedding is not None:
            pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
            x = tok + self.position_embedding(pos)
        x = self.drop(x)
        moe_loss = 0.0
        for block in self.blocks:
            x = block(x)
            if self.cfg.moe:
                moe_loss += block.mlp.last_balance_loss
        x = self.ln_f(x)
        logits = self.lm_head(x)                       # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1), ignore_index=-1)
            if moe_loss:
                loss = loss + moe_loss
        if return_hiddens:
            return logits, loss, x
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        """Continue from idx (list of token ids). Returns the full id list."""
        assert len(idx) > 0, "generate() needs at least one seed token"
        idx = torch.tensor([idx], dtype=torch.long)
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.cfg.block_size \
                else idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx[0].tolist()


@torch.no_grad()
def mean_top1_prob(model, ids, start=0):
    """How confident the model is in tokens ids[start:] given their context.

    One forward pass, teacher-forced: the average top-1 softmax probability
    of the produced tokens. ~1.0 = the model "knows" this text (peaked
    distribution); low = unsure (flat). This is a cheap, honest confidence
    signal for the "ask the memory brain" gate in chat.
    """
    assert isinstance(model, GPT)
    cfg = model.cfg
    if len(ids) <= start or start < 0:
        return 1.0
    # keep only the last block_size tokens (generate() does the same)
    keep = ids[-cfg.block_size:]
    off = len(ids) - len(keep)
    x = torch.tensor([keep], dtype=torch.long)
    logits, _ = model(x)                          # (1, T, V)
    probs = torch.softmax(logits[:, :-1, :], dim=-1)      # (1, T-1, V)
    pos = max(0, start - off)                     # generated positions in probs
    targets = x[:, 1:][:, pos:]
    if targets.numel() == 0:
        return 1.0                                # nothing measurable -> assume known
    p = probs[:, pos:].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(p.mean().item())
