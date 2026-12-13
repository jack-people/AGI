# 导入 PyTorch 核心库
import torch
# 导入神经网络模块
import torch.nn as nn
# 导入模型配置类
from config import TransformerConfig
# 导入词嵌入与位置编码模块
from embedding import TokenAndPositionalEncoding
# 导入单个 Decoder Block
from block import TransformerBlock


# 定义完整的现代 Decoder-only Transformer（GPT 架构）
class GPTModel(nn.Module):
    # 初始化方法
    def __init__(self, cfg: TransformerConfig):
        # 调用父类初始化
        super().__init__()
        # 输入嵌入层：token ID -> d_model 维向量（含位置编码）
        self.emb = TokenAndPositionalEncoding(cfg)
        # 使用 nn.ModuleList 堆叠 n_layers 层 TransformerBlock（确保所有参数被正确注册）
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.n_layers)
        ])
        # 最终的层归一化（Pre-Norm 架构在最后输出前需要再做一次归一化）
        self.ln_f = nn.LayerNorm(cfg.d_model)
        # 语言模型输出头（LM Head）：将 d_model 维向量映射为词表大小 vocab_size 的打分（logits）
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    # 前向传播：输入整数序列 x 形状 (B, T)，输出 logits 形状 (B, T, vocab_size)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 经过嵌入层得到 (B, T, d_model)
        out = self.emb(x)
        # 2. 依次流过每一层 Decoder Block
        for block in self.blocks:
            out = block(out)
        # 3. 经过最终的层归一化
        out = self.ln_f(out)
        # 4. 投影到词表维度，得到每个位置预测下一个 token 的分数
        logits = self.lm_head(out)
        # 返回未归一化的预测分数 logits
        return logits


# 仅当直接运行本文件（python model.py）时执行以下测试代码
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化完整 GPT 模型
    model = GPTModel(cfg)
    # 构造随机整数 token 输入：batch_size=2, seq_len=10
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    # 执行前向传播
    logits = model(x)
    # 打印输出 logits 形状，期望为 torch.Size([2, 10, 1000])
    print("输出 logits 形状:", logits.shape)
