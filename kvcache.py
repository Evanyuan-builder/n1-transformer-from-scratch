"""第五课：KV cache 推理加速实验。

不改 gpt.py 里的模型，只换一种「生成」的算法：
- 朴素生成（gpt.py 的 generate）：每生成一个字，把前面所有字整段重新算一遍。
- KV cache：每一层每个头算过的 K、V 存起来，新字只算自己那一个位置，再和存着的 K、V 做注意力。

实验：
1. 正确性：两种算法在同一个开头下（贪心解码，每步取概率最大的字）生成的结果必须逐字一致，logits 误差要极小。
2. 速度：生成 126 个字的总耗时、每秒生成字数；以及「生成第 n 个字花多久」随 n 的变化。

用法：python kvcache.py [--cpu]   →  打印结果，存 kvcache_results_<设备>.json 和 kvcache_<设备>.png
"""
import json
import platform
import time

import torch
import torch.nn.functional as F

from gpt import GPT


def load_model(device):
    ckpt = torch.load("ckpt_gpt.pt", map_location=device)
    cfg, stoi, itos = ckpt["config"], ckpt["stoi"], ckpt["itos"]
    model = GPT(len(stoi), cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, stoi, itos


@torch.no_grad()
def forward_cached(model, idx_new, cache, start_pos):
    """只算新进来的 token。cache[第几层][第几个头] = (K, V)，会被就地更新。"""
    T = idx_new.shape[1]
    pos = torch.arange(start_pos, start_pos + T, device=idx_new.device)
    x = model.token_embedding(idx_new) + model.position_embedding(pos)
    for i, block in enumerate(model.blocks):
        h = block.ln1(x)
        outs = []
        for j, head in enumerate(block.sa.heads):
            q = head.query(h)
            k = head.key(h)
            v = head.value(h)
            if cache[i][j] is not None:
                k = torch.cat([cache[i][j][0], k], dim=1)
                v = torch.cat([cache[i][j][1], v], dim=1)
            cache[i][j] = (k, v)
            wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
            # 新 token 只能看到自己和之前的位置
            mask = head.tril[start_pos : start_pos + T, : start_pos + T]
            wei = wei.masked_fill(mask == 0, float("-inf"))
            wei = F.softmax(wei, dim=-1)
            outs.append(wei @ v)
        x = x + block.sa.proj(torch.cat(outs, dim=-1))
        x = x + block.ffwd(block.ln2(x))
    x = model.ln_f(x)
    return model.lm_head(x)


@torch.no_grad()
def generate_naive(model, idx, n, step_times=None):
    for _ in range(n):
        t = time.perf_counter()
        logits, _ = model(idx[:, -model.block_size :])
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        sync(idx.device)
        if step_times is not None:
            step_times.append(time.perf_counter() - t)
    return idx


@torch.no_grad()
def generate_cached(model, idx, n, step_times=None):
    # 位置编码和因果掩码只有 block_size 个位置，超出就算不了，直接报错，别悄悄出错
    assert idx.shape[1] + n <= model.block_size, f"KV cache 版最多生成到 {model.block_size} 个字"
    cache = [[None] * len(b.sa.heads) for b in model.blocks]
    t = time.perf_counter()
    logits = forward_cached(model, idx, cache, 0)  # 先把开头整段算一遍（prefill）
    for _ in range(n):
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        sync(idx.device)
        if step_times is not None:
            step_times.append(time.perf_counter() - t)
        t = time.perf_counter()
        if idx.shape[1] < model.block_size:  # 最后一个字生成完就不用再算了
            logits = forward_cached(model, nxt, cache, idx.shape[1] - 1)
    return idx


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main():
    import sys
    use_cpu = "--cpu" in sys.argv or not torch.backends.mps.is_available()
    device = torch.device("cpu" if use_cpu else "mps")
    model, stoi, itos = load_model(device)
    start = torch.tensor([[stoi[c] for c in "明月"]], device=device)
    n_new = model.block_size - start.shape[1]  # 生成到 128 个字的上限
    decode = lambda t: "".join(itos[i] for i in t[0].tolist())

    # 1. 正确性
    out_naive = generate_naive(model, start, n_new)
    out_cached = generate_cached(model, start, n_new)
    same = torch.equal(out_naive, out_cached)
    full_logits, _ = model(out_naive[:, :-1])
    cache = [[None] * len(b.sa.heads) for b in model.blocks]
    inc_logits = torch.cat(
        [forward_cached(model, out_naive[:, p : p + 1], cache, p) for p in range(out_naive.shape[1] - 1)], dim=1
    )
    max_diff = (full_logits - inc_logits).abs().max().item()
    print(f"逐字一致：{same} | logits 最大误差：{max_diff:.2e}")
    assert same, "两种方法生成的字不一致，KV cache 写错了"
    assert max_diff < 1e-3, f"logits 误差 {max_diff} 太大，KV cache 写错了"
    print("生成内容：", decode(out_cached))

    # 2. 速度（先各跑一遍预热，再各跑 5 遍取中位数）
    for f in (generate_naive, generate_cached):
        f(model, start, 10)
    res = {}
    for name, f in [("naive", generate_naive), ("kv_cache", generate_cached)]:
        totals, per_step = [], []
        for _ in range(5):
            st = []
            t = time.perf_counter()
            f(model, start, n_new, st)
            totals.append(time.perf_counter() - t)
            per_step.append(st)
        totals.sort()
        med = totals[len(totals) // 2]
        steps = [sorted(s[k] for s in per_step)[2] for k in range(n_new)]
        res[name] = dict(total_s=med, tokens_per_s=n_new / med, step_ms=[s * 1000 for s in steps])
        print(f"{name:9s} | 生成 {n_new} 字 {med:.3f} 秒 | {n_new / med:6.1f} 字/秒")
    speedup = res["naive"]["total_s"] / res["kv_cache"]["total_s"]
    print(f"加速 {speedup:.2f} 倍")

    res["meta"] = dict(device=str(device), machine=platform.node(), torch=torch.__version__,
                       n_new=n_new, identical=same, max_logit_diff=max_diff, speedup=speedup)
    tag = device.type
    json.dump(res, open(f"kvcache_results_{tag}.json", "w"), ensure_ascii=False, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    x = range(start.shape[1] + 1, start.shape[1] + 1 + n_new)
    plt.plot(x, res["naive"]["step_ms"], label="朴素生成（每次整段重算）")
    plt.plot(x, res["kv_cache"]["step_ms"], label="KV cache（只算新字）")
    plt.xlabel("正在生成第几个字"); plt.ylabel("这一个字花的时间（毫秒）")
    plt.title(f"KV cache：总耗时快 {speedup:.1f} 倍（{device}）")
    plt.legend()
    plt.savefig(f"kvcache_{tag}.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
