"""任务 B：train/val 差距为什么拉大——是过拟合（A），还是验证集和训练集不是一类诗（B）？

只改两个变量，其余全部沿用 gpt.py 的 CONFIG 和模型：
- --split tail     验证集 = 文件最后 10% 的字（gpt.py 原来的切法）
  --split random   按首随机抽约 10% 的字当验证集（按整首抽，不按字抽，免得同一首诗两边都有）
- --n_embd 256 / 128   模型大小

不存模型（不会覆盖 ckpt_gpt.pt），只把每 250 步的 train/val loss 存到 results_b/<tag>.json。

用法：
    python b_experiment.py --split tail   --n_embd 256 --tag E0
    python b_experiment.py --split random --n_embd 256 --tag E1
    python b_experiment.py --split tail   --n_embd 128 --tag E2
    python b_experiment.py --split random --n_embd 128 --tag E3
    python b_experiment.py --split random --n_embd 256 --tag E1_s1 --seed 1   # 量噪声：只换训练种子
    python b_experiment.py --split random --n_embd 256 --tag E1_v1 --split_seed 1   # 量噪声：只换抽哪些诗当验证集
"""
import argparse
import json
import os
import platform
import random
import time

import torch

from gpt import CONFIG, GPT, get_batch


def load_split(path, split, seed):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))  # 词表用全部文本建，两种切法词表完全一样（9273）
    stoi = {ch: i for i, ch in enumerate(chars)}
    if split == "tail":
        n = int(0.9 * len(text))
        train_text, val_text = text[:n], text[n:]
    else:
        poems = [p for p in text.split("\n\n") if p.strip()]
        order = list(range(len(poems)))
        random.Random(seed).shuffle(order)
        val_ids, val_chars, target = set(), 0, 0.1 * len(text)
        for i in order:
            if val_chars >= target:
                break
            val_ids.add(i)
            val_chars += len(poems[i]) + 2
        train_text = "\n\n".join(p for i, p in enumerate(poems) if i not in val_ids)
        val_text = "\n\n".join(p for i, p in enumerate(poems) if i in val_ids)
    enc = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
    return enc(train_text), enc(val_text), len(chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tail", "random"], required=True)
    ap.add_argument("--n_embd", type=int, default=CONFIG["n_embd"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_iters", type=int, default=CONFIG["max_iters"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"], help="只换训练种子（初始化、抽 batch）")
    ap.add_argument("--split_seed", type=int, default=CONFIG["seed"], help="只换随机抽哪些诗当验证集（--split random 时才有用）")
    args = ap.parse_args()

    cfg = dict(CONFIG, n_embd=args.n_embd, max_iters=args.max_iters, seed=args.seed)
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    train_data, val_data, vocab_size = load_split("data.txt", args.split, args.split_seed)
    model = GPT(vocab_size, cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.tag} | split {args.split} | n_embd {cfg['n_embd']} | device {device} | 参数量 {n_params:,} "
          f"| train {len(train_data):,} 字 | val {len(val_data):,} 字", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for name, d in [("train", train_data), ("val", val_data)]:
            losses = torch.zeros(cfg["eval_iters"])
            for k in range(cfg["eval_iters"]):
                _, l = model(*get_batch(d, cfg["block_size"], cfg["batch_size"], device))
                losses[k] = l.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    history = []
    t0 = time.time()
    for step in range(cfg["max_iters"] + 1):
        if step % cfg["eval_interval"] == 0:
            losses = estimate_loss()
            history.append((step, losses["train"], losses["val"]))
            print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| 差距 {losses['val'] - losses['train']:.3f} | {time.time() - t0:.0f}s", flush=True)
        xb, yb = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    os.makedirs("results_b", exist_ok=True)
    json.dump(dict(tag=args.tag, split=args.split, split_seed=args.split_seed, config=cfg, n_params=n_params,
                   train_chars=len(train_data), val_chars=len(val_data), device=device,
                   machine=platform.node(), torch=torch.__version__, seconds=round(time.time() - t0),
                   history=history),
              open(f"results_b/{args.tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
