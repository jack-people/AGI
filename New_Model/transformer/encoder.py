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
# 导入词嵌入与位置编码模块
from embedding import TokenAndPositionalEncoding
# 复用 block.py 中的前馈网络模块
from block import FeedForward


# 定义双向多头自注意力（用于 Encoder：每个位置可以看到序列中的所有位置，无需因果掩码）
class EncoderSelfAttention(nn.Module):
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

        # 定义 Q、K、V 和输出投影层
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # 注意力权重 Dropout 与输出残差 Dropout
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    # 前向传播：输入输出形状均为 (B, T, C)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 解包批大小 B、序列长度 T、隐藏维度 C
        B, T, C = x.shape
        # 线性投影并拆分为多头：(B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 计算缩放点积注意力分数：(B, n_heads, T, T)（双向注意力不做下三角掩码）
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 对最后一维做 softmax 得到注意力权重
        attn = F.softmax(scores, dim=-1)
        # 对注意力权重应用 Dropout
        attn = self.attn_dropout(attn)
        # 用注意力权重对 V 加权求和：(B, n_heads, T, head_dim)
        out = attn @ v

        # 合并多头维度：(B, n_heads, T, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 经过输出投影与残差 Dropout 后返回
        return self.resid_dropout(self.out_proj(out))


# 定义单个 Encoder Block（Pre-Norm + 残差连接）
class EncoderBlock(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 第一个层归一化（放在双向自注意力前）
        self.ln1 = nn.LayerNorm(cfg.d_model)
        # 双向多头自注意力子层
        self.attn = EncoderSelfAttention(cfg)
        # 第二个层归一化（放在前馈网络前）
        self.ln2 = nn.LayerNorm(cfg.d_model)
        # 前馈网络子层
        self.ffn = FeedForward(cfg)

    # 前向传播：输入输出形状均为 (B, T, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm 双向自注意力 + 残差连接
        x = x + self.attn(self.ln1(x))
        # Pre-Norm 前馈网络 + 残差连接
        x = x + self.ffn(self.ln2(x))
        # 返回更新后的特征
        return x


# 定义完整的 Transformer Encoder
class Encoder(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 源序列输入嵌入层（含位置编码）
        self.emb = TokenAndPositionalEncoding(cfg)
        # 堆叠 n_layers 层 EncoderBlock
        self.blocks = nn.ModuleList([
            EncoderBlock(cfg) for _ in range(cfg.n_layers)
        ])
        # 最终的层归一化
        self.ln_f = nn.LayerNorm(cfg.d_model)

    # 前向传播：输入源序列 token ID src (B, T_enc)，输出编码特征 (B, T_enc, d_model)
    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # 1. 经过嵌入层
        out = self.emb(src)
        # 2. 依次流过每一层 EncoderBlock
        for block in self.blocks:
            out = block(out)
        # 3. 经过最终的层归一化
        out = self.ln_f(out)
        # 返回源序列的上下文编码表示
        return out


# 仅当直接运行本文件（python encoder.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化 Encoder
    enc = Encoder(cfg)
    # 构造随机源序列输入：batch_size=2, seq_len=12
    src = torch.randint(0, cfg.vocab_size, (2, 12))
    # 执行前向传播
    out = enc(src)
    # 打印输出形状，期望为 torch.Size([2, 12, 128])
    print("Encoder 输出形状:", out.shape)
