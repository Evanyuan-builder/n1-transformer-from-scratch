# 从零训练一个小型中文 Transformer 语言模型

N1 AI School 入学任务。字符级 tokenizer → embedding → self-attention → MLP → logits → loss → backward → optimizer，全部手写并逐行理解。

- 进度与理解过程：[LEARNING_LOG.md](LEARNING_LOG.md)
- 术语对照：[术语表.md](术语表.md)
- `01_tokenizer.ipynb` — 字符级 tokenizer 与数据集划分

## 数据

全唐诗（[chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)，MIT 许可），繁体转简体。

```
pip install torch opencc-python-reimplemented
python prepare_data.py   # 生成 data.txt
```
