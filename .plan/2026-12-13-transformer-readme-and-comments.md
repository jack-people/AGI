# 2026-12-13-transformer-readme-and-comments

## 1. 为什么要改，要解决什么问题？

- `New_Model/transformer/` 目录下的手写 Transformer 学习项目已完成 Decoder-only（GPT 风格）和 Encoder-Decoder（Seq2Seq 风格）两套架构的代码实现，但缺少项目说明文档（`README.md`），且各模块代码缺少逐行中文注释，不利于初学者后续复习与对照理解张量维度变化。
- 在通读全部文件时，还发现 `block.py` 的 `TransformerBlock.forward` 与 `encoder.py` 的 `EncoderBlock.forward` 中遗漏了 `self.ffn(self.ln2(x))` 的调用（误将 `self.ln2(x)` 加到了 `self.attn(...)` 的输入中），以及 `seq2seq.py` 中存在一条未使用的 `Decoder` 导入。

## 2. 怎么改？

1. **新增说明文档**：创建 `New_Model/transformer/README.md`，包含项目定位、目录结构表、环境要求、各模块快速验证命令与预期输出。
2. **补充逐行注释与清理**：为 `New_Model/transformer/` 下的全部 8 个 Python 文件（`config.py`、`embedding.py`、`attention.py`、`block.py`、`model.py`、`train.py`、`encoder.py`、`seq2seq.py`）补充逐行中文注释，说明每一步的张量形状变化与模块职责，并清理已完成的 `# TODO` 占位注释。
3. **修复前馈网络残差连接与冗余导入**：
   - 修复 `block.py` 中 `TransformerBlock.forward` 与 `encoder.py` 中 `EncoderBlock.forward` 的 Pre-Norm + 残差连接逻辑，使其分别经过 `self.attn(self.ln1(x))` 和 `self.ffn(self.ln2(x))`。
   - 移除 `seq2seq.py` 中未使用的 `from torch.utils.data.datapipes.utils.decoder import Decoder` 导入。

## 3. 这样改的依据是什么？

- 用户明确要求为 `New_Model/transformer` 添加 `README.md`，并为该文件夹下所有文件添加逐行注释。
- `TransformerBlock` 与 `EncoderBlock` 的标准 Pre-Norm 结构要求注意力子层与前馈网络子层各自独立执行 `x = x + sublayer(ln(x))`，修复后才能真正激活 `FeedForward` 模块的非线性变换能力。
- 所有 8 个脚本均已重新运行验证，确认输出张量形状与训练收敛结果符合预期。
