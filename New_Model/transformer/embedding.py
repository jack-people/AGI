# 导入 PyTorch 核心库
import torch
# 导入 PyTorch 神经网络模块基类与常用层
import torch.nn as nn
# 导入我们自定义的模型配置类
from config import TransformerConfig


# 定义输入嵌入层：把离散的 token ID 映射为连续向量，并加上位置信息
class TokenAndPositionalEncoding(nn.Module):
    # 初始化方法，接收模型配置 cfg
    def __init__(self, cfg: TransformerConfig):
        # 调用父类 nn.Module 的初始化方法（PyTorch 固定写法）
        super().__init__()
        # 词嵌入查表层：把 [0, vocab_size) 的整数映射成 d_model 维向量
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # 位置嵌入查表层：把 [0, max_seq_len) 的位置编号映射成 d_model 维向量
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        # Dropout 层：按 cfg.dropout 概率随机置零部分特征，防止过拟合
        self.dropout = nn.Dropout(cfg.dropout)

    # 前向传播：输入 x 形状为 (batch_size, seq_len)，元素为整数 token ID
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 从输入张量解包出批大小 batch_size 和当前序列长度 seq_len
        batch_size, seq_len = x.shape
        # 生成位置索引 [0, 1, ..., seq_len - 1]，并确保与 x 在同一设备（CPU/GPU）上
        pos = torch.arange(0, seq_len, device=x.device)
        # 查表得到词向量，输出形状为 (batch_size, seq_len, d_model)
        tok_emb = self.token_emb(x)
        # 查表得到位置向量，输出形状为 (seq_len, d_model)
        pos_emb = self.pos_emb(pos)
        # 将词向量与位置向量广播相加，再经过 Dropout，输出 (batch_size, seq_len, d_model)
        return self.dropout(tok_emb + pos_emb)


# 仅当直接运行本文件（python embedding.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化嵌入层
    emb = TokenAndPositionalEncoding(cfg)
    # 构造随机整数输入：batch_size=2, seq_len=10
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    # 执行前向传播
    out = emb(x)
    # 打印输出张量形状，期望为 torch.Size([2, 10, 128])
    print("输出形状：", out.shape)
