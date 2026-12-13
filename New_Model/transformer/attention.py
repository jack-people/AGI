# 导入 math 模块，用于计算平方根缩放因子 sqrt(head_dim)
import math
# 导入 PyTorch 核心库
import torch
# 导入神经网络模块
import torch.nn as nn
# 导入函数式接口（如 softmax）
import torch.nn.functional as F
# 导入模型配置类
from config import TransformerConfig


# 定义因果多头自注意力（Causal Self-Attention），用于 Decoder-only 或 Decoder 自注意力层
class CausalSelfAttention(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 记录注意力头数
        self.n_heads = cfg.n_heads
        # 记录模型隐藏维度
        self.d_model = cfg.d_model
        # 计算每个注意力头的维度
        self.head_dim = cfg.d_model // cfg.n_heads

        # 定义生成 Query（查询）向量的线性投影层
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # 定义生成 Key（键）向量的线性投影层
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # 定义生成 Value（值）向量的线性投影层
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # 定义多头拼接后的输出线性投影层
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # 注意力权重上的 Dropout
        self.attn_dropout = nn.Dropout(cfg.dropout)
        # 输出投影后的残差 Dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    # 前向传播：输入 x 形状为 (B, T, C)，其中 B=batch_size, T=seq_len, C=d_model
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 获取输入张量的三个维度
        B, T, C = x.shape

        # 计算 Q 并拆成多头：(B, T, C) -> (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 计算 K 并拆成多头：(B, n_heads, T, head_dim)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 计算 V 并拆成多头：(B, n_heads, T, head_dim)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 计算 Q 与 K^T 的点积并除以 sqrt(head_dim) 防止梯度消失，得到 (B, n_heads, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 构造 T x T 的下三角矩阵（对角线及以下为 1，以上为 0），实现因果掩码
        mask = torch.tril(torch.ones(T, T, device=x.device))
        # 将上三角（未来位置，mask == 0）的注意力分数设为 -inf，softmax 后概率变为 0
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # 对最后一维做 softmax，把分数归一化为和为 1 的注意力权重
        attn = F.softmax(scores, dim=-1)
        # 对注意力权重应用 Dropout
        attn = self.attn_dropout(attn)
        # 用注意力权重对 V 加权求和，输出形状 (B, n_heads, T, head_dim)
        out = attn @ v

        # 把多头维度转回并合并：(B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 经过输出投影层和残差 Dropout 后返回
        return self.resid_dropout(self.out_proj(out))


# 仅当直接运行本文件（python attention.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化因果多头自注意力模块
    attn = CausalSelfAttention(cfg)
    # 构造随机浮点输入张量：batch_size=2, seq_len=10, d_model=128
    x = torch.randn(2, 10, cfg.d_model)
    # 执行前向传播
    out = attn(x)
    # 打印输出形状，期望为 torch.Size([2, 10, 128])
    print("输出形状:", out.shape)
