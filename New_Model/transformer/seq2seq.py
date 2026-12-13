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
# 导入因果多头自注意力模块（用于 Decoder 自注意力）
from attention import CausalSelfAttention
# 导入前馈网络模块
from block import FeedForward
# 导入完整的 Encoder 模块
from encoder import Encoder


# 定义交叉多头注意力（Cross-Attention）：Q 来自 Decoder，K 和 V 来自 Encoder 输出
class CrossAttention(nn.Module):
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

        # Q 投影层（作用于 Decoder 特征）
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # K 投影层（作用于 Encoder 特征）
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # V 投影层（作用于 Encoder 特征）
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # 多头合并后的输出投影层
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # 注意力权重 Dropout 与输出残差 Dropout
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    # 前向传播：x 为 Decoder 特征 (B, T_dec, C)，enc_out 为 Encoder 特征 (B, T_enc, C)
    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        # 获取批大小 B、Decoder 长度 T_dec、隐藏维度 C
        B, T_dec, C = x.shape
        # 获取 Encoder 序列长度 T_enc
        T_enc = enc_out.shape[1]

        # Q 来自 Decoder 特征 x，形状 (B, n_heads, T_dec, head_dim)
        q = self.q_proj(x).view(B, T_dec, self.n_heads, self.head_dim).transpose(1, 2)
        # K 来自 Encoder 输出 enc_out，形状 (B, n_heads, T_enc, head_dim)
        k = self.k_proj(enc_out).view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)
        # V 来自 Encoder 输出 enc_out，形状 (B, n_heads, T_enc, head_dim)
        v = self.v_proj(enc_out).view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)

        # 计算交叉注意力分数：(B, n_heads, T_dec, T_enc)（不需要因果掩码）
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 对最后一维（T_enc 维度）做 softmax 归一化
        attn = F.softmax(scores, dim=-1)
        # 对注意力权重应用 Dropout
        attn = self.attn_dropout(attn)
        # 用注意力权重对 V 加权求和，得到 (B, n_heads, T_dec, head_dim)
        out = attn @ v
        # 合并多头维度：(B, n_heads, T_dec, head_dim) -> (B, T_dec, C)
        out = out.transpose(1, 2).contiguous().view(B, T_dec, C)
        # 经过输出投影与残差 Dropout 后返回
        return self.resid_dropout(self.out_proj(out))


# 定义带有 Cross-Attention 的 Decoder Block（原论文完整 Transformer 的 Decoder 层）
class EncoderDecoderBlock(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 第一段归一化与因果自注意力（只看目标序列自身历史）
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = CausalSelfAttention(cfg)
        # 第二段归一化与交叉注意力（结合源序列 Encoder 输出）
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = CrossAttention(cfg)
        # 第三段归一化与前馈网络
        self.ln3 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    # 前向传播：接收 Decoder 特征 x 和 Encoder 输出 enc_out
    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        # 1. Pre-Norm 因果自注意力 + 残差连接
        x = x + self.self_attn(self.ln1(x))
        # 2. Pre-Norm 交叉注意力 + 残差连接
        x = x + self.cross_attn(self.ln2(x), enc_out)
        # 3. Pre-Norm 前馈网络 + 残差连接
        x = x + self.ffn(self.ln3(x))
        # 返回更新后的 Decoder 特征
        return x


# 定义完整的 Encoder-Decoder Transformer（Seq2Seq 架构）
class Seq2SeqTransformer(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 编码器：负责将源序列 src 编码为上下文表示 enc_out
        self.encoder = Encoder(cfg)
        # 解码器输入嵌入层（含位置编码）
        self.dec_emb = TokenAndPositionalEncoding(cfg)
        # 堆叠 n_layers 层 EncoderDecoderBlock
        self.dec_blocks = nn.ModuleList([EncoderDecoderBlock(cfg) for _ in range(cfg.n_layers)])
        # 解码器最终层归一化
        self.lnf = nn.LayerNorm(cfg.d_model)
        # 输出头：将 d_model 维特征映射为词表大小 vocab_size 的预测分数
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    # 前向传播：src 为源序列 (B, T_enc)，tgt 为目标序列 (B, T_dec)
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # 1. 先用 Encoder 编码源序列，得到 enc_out: (B, T_enc, d_model)
        enc_out = self.encoder(src)
        # 2. 对目标序列 tgt 做词嵌入和位置编码：(B, T_dec, d_model)
        x = self.dec_emb(tgt)
        # 3. 依次流过每一层 EncoderDecoderBlock，同时融合 enc_out
        for block in self.dec_blocks:
            x = block(x, enc_out)
        # 4. 经过最终层归一化
        x = self.lnf(x)
        # 5. 映射到词表维度，得到每个目标位置的预测 logits: (B, T_dec, vocab_size)
        x = self.lm_head(x)
        # 返回 logits
        return x


# 仅当直接运行本文件（python seq2seq.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化完整 Seq2Seq Transformer 模型
    model = Seq2SeqTransformer(cfg)
    # 构造随机源序列输入：batch_size=2, 源长度=12
    src = torch.randint(0, cfg.vocab_size, (2, 12))
    # 构造随机目标序列输入：batch_size=2, 目标长度=10
    tgt = torch.randint(0, cfg.vocab_size, (2, 10))
    # 执行前向传播
    logits = model(src, tgt)
    # 打印输出 logits 形状，期望为 torch.Size([2, 10, 1000])
    print("Seq2Seq 输出 logits 形状:", logits.shape)
