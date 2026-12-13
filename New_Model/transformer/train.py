# 导入 PyTorch 核心库
import torch
# 导入函数式接口（如交叉熵损失函数 cross_entropy）
import torch.nn.functional as F
# 导入模型配置类
from config import TransformerConfig
# 导入完整的 GPT 模型
from model import GPTModel


# 构造合成训练数据：让模型学习“连续数数”（Next-Token Prediction）
def get_batch(batch_size=16, seq_len=16, vocab_size=1000):
    # 为每条样本随机生成一个起始数字，形状 (batch_size, 1)
    starts = torch.randint(0, vocab_size - seq_len - 1, (batch_size, 1))
    # 通过广播加法生成连续递增序列，长度为 seq_len + 1
    seq = starts + torch.arange(seq_len + 1)
    # 输入 x 取前 seq_len 个数字，形状 (batch_size, seq_len)
    x = seq[:, :-1]
    # 目标 y 取后 seq_len 个数字（即 x 往右错一位），形状 (batch_size, seq_len)
    y = seq[:, 1:]
    # 返回输入与标签对
    return x, y


# 仅当直接运行本文件（python train.py）时执行训练循环
if __name__ == "__main__":
    # 创建默认配置
    cfg = TransformerConfig()
    # 实例化 GPT 模型
    model = GPTModel(cfg)
    # 创建 AdamW 优化器，学习率设为 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 迭代训练 100 步
    for step in range(1, 101):
        # 获取一个批次的训练数据
        x, y = get_batch(vocab_size=cfg.vocab_size)

        # 1. 前向传播：得到每个位置的词表预测分数 logits，形状 (B, T, vocab_size)
        logits = model(x)
        # 2. 计算交叉熵损失：把 (B, T) 展平为 (B * T) 以匹配 cross_entropy 输入要求
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1))

        # 3. 反向传播与参数更新三件套：
        # 清空上一步残留的梯度
        optimizer.zero_grad()
        # 反向传播计算所有可训练参数的梯度
        loss.backward()
        # 根据梯度更新模型权重
        optimizer.step()

        # 每 20 步打印一次当前步数与损失值，观察训练收敛情况
        if step % 20 == 0:
            print(f"Step {step:3d} | Loss: {loss.item():.4f}")
