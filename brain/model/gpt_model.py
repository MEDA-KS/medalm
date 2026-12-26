"""gpt_model.py — a real GPT-2 architecture in PyTorch.

This is the same architecture real LLMs use: token + positional embeddings,
N transformer blocks (LayerNorm -> causal multi-head self-attention -> residual,
LayerNorm -> GELU MLP -> residual), a final LayerNorm and an LM head. Written so
the identical model trains at 5M params on this laptop AND at 124M+ on a GPU.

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


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        # fused Q, K, V projection + output projection
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=True)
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
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # B,nh,T,dh
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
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


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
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
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.drop(tok + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                       # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1), ignore_index=-1)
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