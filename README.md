# 从零训练一个小型中文 Transformer 语言模型

N1 AI School 入学任务。在全唐诗上，从字符级 tokenizer 一路手写到 6 层 GPT：token → embedding → attention → MLP → logits → loss → backward → optimizer；附加实验是 KV cache 推理加速。

**任务 A 报告：[REPORT_A.md](REPORT_A.md)**（PDF：[REPORT_A.pdf](REPORT_A.pdf)）

| 课 | 笔记本 | 内容 | val loss |
|---|---|---|---|
| 1 | `01_tokenizer.ipynb` | 字符级 tokenizer、训练/验证集划分 | — |
| 2 | `02_bigram.ipynb` | bigram、交叉熵、backward、AdamW、第一次完整训练循环 | 5.98 |
| 3 | `03_attention.ipynb` | 位置编码、因果掩码、单头 self-attention、注意力热力图 | 5.82 |
| 4 | `04_gpt.ipynb` + `gpt.py` | 多头、MLP、残差、LayerNorm，6 层 GPT（952 万参数） | 4.70 |
| 5 | `05_kvcache.ipynb` + `kvcache.py` | KV cache：CPU 加速 3.77 倍，GPU 1.08 倍（开销受限） | — |

- 学习过程：[LEARNING_LOG.md](LEARNING_LOG.md)（每课的「原来以为 X → 其实是 Y」）
- 术语对照：[术语表.md](术语表.md)

## 复现

```
pip install torch opencc-python-reimplemented matplotlib
python prepare_data.py      # 下载全唐诗（chinese-poetry，MIT），繁转简，生成 data.txt
python gpt.py               # 训练第四课模型，存 ckpt_gpt.pt 与 loss 曲线
python kvcache.py [--cpu]   # 第五课实验
```

## 参考

第一至四课的结构与部分代码写法参考 Andrej Karpathy 的 [Let's build GPT: from scratch](https://github.com/karpathy/ng-video-lecture)（MIT 许可）。语料换成中文全唐诗，KV cache 实验为新增。
