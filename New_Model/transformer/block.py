# 导入 PyTorch 核心库
import torch
# 导入神经网络模块
import torch.nn as nn
# 导入模型配置类
from config import TransformerConfig
# 导入因果多头自注意力模块
from attention import CausalSelfAttention


# 定义前馈神经网络（Feed-Forward Network / MLP），对每个位置独立做非线性变换
class FeedForward(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 使用 nn.Sequential 按顺序串联前馈网络各层
        self.net = nn.Sequential(
            # 第一层线性变换：将维度从 d_model 升维到 d_ff
            nn.Linear(cfg.d_model, cfg.d_ff),
            # GELU 平滑非线性激活函数（现代 Transformer 常用）
            nn.GELU(),
            # 第二层线性变换：将维度从 d_ff 降回 d_model
            nn.Linear(cfg.d_ff, cfg.d_model),
            # Dropout 防止过拟合
            nn.Dropout(cfg.dropout),
        )

    # 前向传播：输入和输出形状均为 (B, T, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 顺序流过定义好的前馈网络
        return self.net(x)


# 定义单个 Decoder Transformer Block（采用 Pre-Norm + 残差连接结构）
class TransformerBlock(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 第一个层归一化（放在自注意力之前）
        self.ln1 = nn.LayerNorm(cfg.d_model)
        # 因果多头自注意力子层
        self.attn = CausalSelfAttention(cfg)
        # 第二个层归一化（放在前馈网络之前）
        self.ln2 = nn.LayerNorm(cfg.d_model)
        # 前馈网络子层
        self.ffn = FeedForward(cfg)

    # 前向传播：输入输出形状均为 (B, T, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm 自注意力 + 残差连接
        x = x + self.attn(self.ln1(x))
        # Pre-Norm 前馈网络 + 残差连接
        x = x + self.ffn(self.ln2(x))
        # 返回更新后的隐藏状态
        return x


# 仅当直接运行本文件（python block.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化一个 TransformerBlock
    block = TransformerBlock(cfg)
    # 构造随机浮点输入张量：batch_size=2, seq_len=10, d_model=128
    x = torch.randn(2, 10, cfg.d_model)
    # 执行前向传播
    out = block(x)
    # 打印输出形状，期望为 torch.Size([2, 10, 128])
    print("输出形状:", out.shape)
