# 导入 dataclass 装饰器，用于简洁地定义只存配置数据的类
from dataclasses import dataclass


# 使用 @dataclass 自动生成 __init__、__repr__ 等常用方法
@dataclass
class TransformerConfig:
    # 词表大小：模型最多认识多少个不同的 token（字符或词）
    vocab_size: int = 1000
    # 最大序列长度：模型一次最多能处理的上下文 token 数量
    max_seq_len: int = 64
    # 隐藏层维度（embedding 维度）：每个 token 用多少维的向量表示
    d_model: int = 128
    # Transformer 层数：堆叠多少个 Decoder / Encoder Block
    n_layers: int = 4
    # 多头注意力的头数：把 d_model 拆成多少个并行注意力头
    n_heads: int = 4
    # 前馈网络（FFN）中间层的隐藏维度，通常设为 4 * d_model
    d_ff: int = 512
    # Dropout 丢弃率：训练时随机失活部分神经元，防止过拟合
    dropout: float = 0.1

    # __post_init__ 会在 dataclass 自动生成的 __init__ 执行完毕后自动调用
    def __post_init__(self):
        # 检查 d_model 能否被 n_heads 整除，确保每个头的维度 head_dim 是整数
        assert self.d_model % self.n_heads == 0, "d_model 必须能被 n_heads 整除"


# 仅当直接运行本文件（python config.py）时执行以下测试代码
if __name__ == "__main__":
    # 使用默认参数实例化配置对象
    cfg = TransformerConfig()
    # 打印配置内容，确认所有字段和默认值正常
    print(cfg)
