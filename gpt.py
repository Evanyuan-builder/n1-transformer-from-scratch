"""第四课：完整的小 GPT（多头注意力 + MLP + 残差 + LayerNorm），在全唐诗上训练。

用法：
    python gpt.py              # 按下面 CONFIG 训练，结束后存 ckpt_gpt.pt 和 loss_04_gpt.png
    python gpt.py --quick      # 只跑 200 步，检查能不能跑通
"""
import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(
    block_size=128,   # 上下文长度：一次最多看 128 个字
    batch_size=64,
    n_embd=256,       # 每个 token 的向量长度
    n_head=8,         # 注意力头数，每个头 256 / 8 = 32 维
    n_layer=6,        # Transformer block 叠几层
    dropout=0.2,
    lr=3e-4,
    max_iters=5000,
    eval_interval=250,
    eval_iters=100,
    seed=1337,
)


# ---------- 数据 ----------

def load_data(path="data.txt"):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], stoi, itos


def get_batch(d, block_size, batch_size, device):
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------- 模型 ----------

class Head(nn.Module):
    """一个注意力头：和第三课一样。"""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ self.value(x)


class MultiHeadAttention(nn.Module):
    """多头：几个头并排各看各的，结果拼起来，再过一个线性层。"""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """MLP：线性层放大 4 倍 → ReLU → 线性层缩回来。每个位置各算各的。"""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """一个 Transformer block：先交流（attention），再思考（MLP），两步都带残差和 LayerNorm。"""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)
        return idx


# ---------- 训练 ----------

def main():
    cfg = dict(CONFIG)
    if "--quick" in sys.argv:
        cfg.update(max_iters=200, eval_interval=100, eval_iters=10)
    torch.manual_seed(cfg["seed"])
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    train_data, val_data, stoi, itos = load_data()
    vocab_size = len(stoi)
    model = GPT(vocab_size, cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device} | vocab {vocab_size} | 参数量 {n_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split, d in [("train", train_data), ("val", val_data)]:
            losses = torch.zeros(cfg["eval_iters"])
            for k in range(cfg["eval_iters"]):
                _, l = model(*get_batch(d, cfg["block_size"], cfg["batch_size"], device))
                losses[k] = l.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    history = []
    t0 = time.time()
    for step in range(cfg["max_iters"] + 1):
        if step % cfg["eval_interval"] == 0:
            losses = estimate_loss()
            history.append((step, losses["train"], losses["val"]))
            print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} | {time.time() - t0:.0f}s", flush=True)
        xb, yb = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if "--quick" in sys.argv:
        return
    torch.save({"model": model.state_dict(), "config": cfg, "stoi": stoi, "itos": itos}, "ckpt_gpt.pt")
    json.dump(history, open("history_04_gpt.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    steps, tr, va = zip(*history)
    plt.plot(steps, tr, label="train")
    plt.plot(steps, va, label="val")
    plt.axhline(5.98, ls="--", c="gray", label="第二课 bigram val")
    plt.axhline(5.82, ls=":", c="gray", label="第三课 单头 attention val")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend()
    plt.title(f"第四课：{cfg['n_layer']} 层 GPT，{n_params / 1e6:.1f}M 参数")
    plt.savefig("loss_04_gpt.png", dpi=150, bbox_inches="tight")

    model.eval()
    start = torch.tensor([[stoi[c] for c in "明月"]], device=device)
    print("".join(itos[i] for i in model.generate(start, 300)[0].tolist()))


if __name__ == "__main__":
    main()
