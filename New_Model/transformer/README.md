# 从零手写 Transformer（PyTorch 学习项目）

本项目用纯 PyTorch 从零实现了两套完整的 Transformer 架构，所有代码均配有逐行中文注释，适合初学者对照学习张量维度变化与模块组装逻辑：

1. **现代 Decoder-only 架构（GPT 风格）**：用于自回归语言建模（Next-Token Prediction）。
2. **经典 Encoder-Decoder 架构（Seq2Seq 风格）**：还原 *Attention Is All You Need* 原论文的编码器-解码器结构。

---

## 目录结构

| 文件 | 核心类 / 函数 | 说明 |
| :--- | :--- | :--- |
| `config.py` | `TransformerConfig` | 超参数配置（`vocab_size`、`max_seq_len`、`d_model`、`n_layers`、`n_heads`、`d_ff`、`dropout`）及整除校验 |
| `embedding.py` | `TokenAndPositionalEncoding` | Token 嵌入与可学习位置编码相加 |
| `attention.py` | `CausalSelfAttention` | 因果多头自注意力（含下三角掩码，防止偷看未来信息） |
| `block.py` | `FeedForward`、`TransformerBlock` | 前馈网络（GELU）与 Pre-Norm 残差连接 Decoder 块 |
| `model.py` | `GPTModel` | 完整 Decoder-only Transformer 模型 |
| `train.py` | `get_batch` | 合成递增序列训练脚本（验证 Loss 稳定下降） |
| `encoder.py` | `EncoderSelfAttention`、`EncoderBlock`、`Encoder` | 双向多头自注意力与完整编码器 |
| `seq2seq.py` | `CrossAttention`、`EncoderDecoderBlock`、`Seq2SeqTransformer` | 交叉注意力与完整 Encoder-Decoder Transformer 模型 |

---

## 环境要求

- Python >= 3.10（本项目实测为 Python 3.12.7）
- PyTorch（本项目实测为 `torch 2.14.1+cu130`）

---

## 快速验证

在 `New_Model/transformer` 目录下按顺序运行各模块自带测试：

```bash
python config.py
python embedding.py
python attention.py
python block.py
python model.py
python train.py
python encoder.py
python seq2seq.py
```

### 预期输出说明

- `config.py`：打印 `TransformerConfig(...)` 默认配置。
- `embedding.py` / `attention.py` / `block.py`：输出张量形状 `torch.Size([2, 10, 128])`。
- `model.py`：输出 `logits` 形状 `torch.Size([2, 10, 1000])`。
- `train.py`：每 20 步打印一次 Loss，100 步内 Loss 从约 `6.5` 下降到 `4.0` 以下。
- `encoder.py`：输出编码特征形状 `torch.Size([2, 12, 128])`。
- `seq2seq.py`：输出 `logits` 形状 `torch.Size([2, 10, 1000])`。
