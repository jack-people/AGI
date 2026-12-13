# 从头手写 Transformer 计划

日期：2026-12-13
分支：`cursor/next-gen-model-architecture-6496`

## 为什么要做，要解决什么问题？

用户的最终目标是改造网络结构，使“模块化”（用户定义为卷积核意义上的模块）与“并行”成为一等公民。当前两条已有路线都不适合直接承担这个基线：

1. `New_Model/prototype/` 是符号系统加规则引擎，参数几乎不参与前向计算，不能验证梯度驱动的模块替换。
2. `New_Model/qwen4_mini/` 虽然可以训练，但网络定义来自 `transformers` 库，其中线性注意力、MoE 路由、词组表和索引器交织在一起；要判断某个结构改动的因果效果，必须先排除库实现细节的干扰。

因此需要一份完全由自己掌控的、最小的 decoder-only Transformer 基线：前向的每一步都自己写，反向交给 PyTorch autograd，训练、检查、生成全部闭环，且每个组件都可以单独替换。这个基线跑通并通过有效性检查后，才具备把注意力或前馈层替换为并行模块、再做消融实验的前提。

本文件只记录计划，不改变任何代码。

## 怎么改？

### 1. 范围与边界

- 实现对象：decoder-only、自回归、仅文本的 Transformer；结构参照 GPT 系列，而不是完整复刻 Qwen4。
- “手写”的定义：
  - 自己实现词嵌入、位置编码、因果掩码、缩放点积注意力、多头拆分与合并、残差、层归一化、SwiGLU 前馈、输出投影、损失计算、采样与 KV Cache。
  - 禁止使用 `nn.Transformer`、`nn.MultiheadAttention`、`nn.TransformerEncoderLayer`、`nn.functional.scaled_dot_product_attention` 作为前向组成部分。
  - 反向传播使用 PyTorch autograd；不手写 backward。可选的第二阶段再用 NumPy 实现手工反向，作为教学核对，不进入主线。
  - `F.scaled_dot_product_attention` 只作为验收参照物，不参与模型前向。
- 不包含：视觉编码器、MoE、线性注意力、词组表、稀疏索引器、多词预测、预训练权重加载。

### 2. 建议目录与文件

新增 `New_Model/scratch_transformer/`，文件职责如下：

| 文件 | 职责 |
| --- | --- |
| `config.py` | 用 dataclass 保存全部超参数，含随机种子；配置即实验记录 |
| `modules.py` | 手写组件：`CausalSelfAttention`、`SwiGLUMLP`、`Block`、`RMSNorm`（或 LayerNorm）、旋转位置编码 |
| `model.py` | 词嵌入、层堆叠、最终归一化、lm_head、手写生成与 KV Cache |
| `masking.py` | 因果掩码与 padding 掩码的构造，集中管理，避免散落各处 |
| `data.py` | 确定性合成语料、字符级词表、训练/保留集切分、批构造 |
| `train.py` | 训练循环、学习率预热与余弦衰减、梯度裁剪、检查点、日志 |
| `check.py` | 参数有效性检查（沿用 `check_grads.py` 的 A—F 项） |
| `tests/` | 单元测试：形状、因果性、掩码、数值一致性、保存加载、生成一致性 |
| `README.md` | 运行命令、验收命令、当前结果 |

计划文件本身放在 `.plan/2026-12-13-scratch-transformer-plan.md`，随代码一并提交推送。

### 3. 模型结构与张量形状

默认配置采用现代 decoder-only 结构：Pre-LN、RoPE、SwiGLU、因果自注意力。具体张量形状在主实现中写成断言，避免“维度碰巧对上”。

| 配置项 | 默认值 | 理由 |
| --- | --- | --- |
| `d_model` | 256 | RTX 2070（8GB）上留足余量 |
| `n_layers` | 6 | 足以观察层间行为，训练时间短 |
| `n_heads` | 4 | 每头 64 维，便于核对注意力矩阵 |
| `d_ff` | 1024 | 前馈 Expansion 为 4 倍 |
| `seq_len` | 256 | 训练与生成统一上限 |
| `vocab_size` | 字符级，由语料确定 | 避免下载分词器，词表规模可核对 |
| `batch_size` | 16 | 约千万级参数，显存留有余量 |
| `tie_embeddings` | True | 先减少参数量；可配置关闭 |
| `pos_encoding` | RoPE | 与后续 Qwen4 改造保持同一套位置编码语义 |

前向计算按以下顺序逐项手写并分别测试：

1. `x = tok_emb(input_ids)`，形状 `[B, T, C]`。
2. 每层：`h = norm_1(x)`；`q, k, v = h @ Wq, h @ Wk, h @ Wv`。
3. 按头拆分为 `[B, H, T, d_h]`；对 `q, k` 施加 RoPE。
4. `scores = q @ k.transpose(-1, -2) / sqrt(d_k)`，形状 `[B, H, T, T]`。
5. 加上因果掩码：`-inf` 覆盖未来位置；padding 位置同样置为 `-inf`。
6. `attn = softmax(scores, dim=-1)`（内部减最大值保证数值稳定）；`ctx = attn @ v`。
7. 合并头，过 `W_o`；残差 `x = x + dropout(W_o(ctx))`。
8. FFN：`x = x + dropout(W_2(SiLU(xW_1) * xW_3))`（Pre-LN 版本中先过 `norm_2`）。
9. 最后一层后过最终 LayerNorm/RMSNorm，`logits = lm_head(x)`，形状 `[B, T, V]`。
10. 损失：`cross_entropy(logits[:, :-1], labels[:, 1:])`，padding 用 `-100` 忽略。

## 分阶段实施与验收门槛

每一阶段必须通过对应检查才进入下一阶段；不通过就停在该阶段排查，不累积未完成代码。

### 阶段 0：环境与骨架

- 使用本机 Python 3.12 的实际解释器（以 `where python` 实测结果为准；工作区备忘记录可用路径为 `C:/Users/Peopl/AppData/Local/Programs/Python/Python312/python.exe`，且该环境已安装 `torch` 2.x CUDA 版），确认 `torch.cuda.is_available()` 为 `True`。
- 新建 `New_Model/scratch_transformer/`，先放入 `config.py` 和空的包 `__init__.py`。
- 输出：环境检查记录写入计划文件尾部或单独的检查报告。

### 阶段 1：单头注意力与因果性

- 实现 embedding、单头 `q/k/v`、缩放点积、因果掩码、softmax、输出投影。
- 测试：
  - 随机输入下所有张量形状正确；
  - attention 矩阵每一行的和为 1（被掩码的位置为 0）；
  - 把第 `t` 个 token 的值扰动，只有位置 `>= t` 的输出发生变化（因果性测试）；
  - 手写 attention 与 `torch.nn.functional.scaled_dot_product_attention` 在 float32 下逐元素最大误差小于 `1e-5`。
- 不引入任何完整 Transformer 层。

### 阶段 2：多头、Pre-LN、SwiGLU、堆叠

- 加入多头拆分/合并、RoPE、Pre-LN、SwiGLU FFN、残差 dropout，堆叠成 N 层 decoder-only 模型。
- 增加输出 norm 与 `lm_head`，可选择 tying。
- 测试：随机权重下前向 loss 有限、无 NaN；参数量符合估算；单独关闭 RoPE 仍可前向（开关验证）。

### 阶段 3：数据与训练闭环

- 数据：脚本内用固定种子生成确定性合成语料（短句重复、拷贝、简单状态转移三类），按序列索引切成训练集与未见集；不下载外部语料，避免数据泄漏。
- 训练：AdamW、warmup + cosine、梯度裁剪、float32（本机显卡无原生 bfloat16）、逐 step 记录 train loss 与 held-out loss。
- 测试：小样本过拟合成功；训练后 loss 明显低于未训练初始化（见验收标准）；checkpoint 保存/加载后 logits 完全一致。

### 阶段 4：生成与 KV Cache

- 实现贪心与 temperature/top-k 采样；逐层缓存 K/V，解码时只计算新 token。
- 测试：KV Cache 生成的 logits 与一次性全序列前向重算的最大误差小于 `1e-5`；因果掩码在缓存模式下仍正确。

### 阶段 5：接口预留给模块化与并行实验

本阶段只做结构预留，不在本计划内实现新的网络组件：

- 把每层的 `attention_fn` 和 `ffn_fn` 暴露为可替换函数，配置里指定实现名；
- 在 block 内预留“并行分支 + 融合”的调用点，分支数量可配置；
- 文档记录将来把某个分支替换为卷积核式模块的位置，以及对应的消融实验方式（替换前后分别跑阶段 3 的全部验收项）。

## 验收标准（硬性，缺一不可）

以下标准与 `New_Model/qwen4_mini/check_grads.py` 的检查项 A–F 对齐，禁止用“能跑通”代替：

1. **未训练基线**：同一批 held-out 数据，随机初始化模型的 loss 高于训练后 loss，下降幅度至少 10%。
2. **逐参数梯度**：所有参与计算的参数都收到非零梯度；例外必须显式声明理由（例如 padding idx 未使用）。
3. **扰动检验**：对任一组参数加扰动，输出必须改变；否则该参数是摆设。
4. **保存加载一致**：保存后重新加载，logits 与 loss 的最大绝对误差小于 `1e-6`。
5. **训练集与未见集分离**：两者 loss 同时报告；不得只报训练集结果。
6. **小样本过拟合**：固定 8–32 条样本训练后，训练集 loss 必须显著下降。
7. **消融有效**：关闭因果掩码或把注意力替换成常数输出， held-out loss 不应优于基线。
8. **数值对照**：手写 attention 与 `F.scaled_dot_product_attention` 的最大误差小于 `1e-5`。
9. **KV Cache 一致**：缓存解码与全序列重算的 logits 最大误差小于 `1e-5`。

## 规模建议（本机 RTX 2070，8GB）

| 参数 | 建议值 | 理由 |
| --- | --- | --- |
| `d_model` | 256 | 足够验证多头行为，显存余量大 |
| `n_layers` | 6 | 能观察层间残差累积，训练成本低 |
| `n_heads` | 4 | 每头 64 维，便于手工核对矩阵 |
| `d_ff` | 1024 | 约 4 倍扩展 |
| `seq_len` | 256 | 注意力矩阵 4×256×256，易于检查 |
| `batch_size` | 16 | 单次前向反向预计远低于 8GB |
| `vocab_size` | 字符级 65 或 BPE 4096 | 字符级便于调试，BPE 便于后续语言任务 |
| 精度 | float32 | 本机显卡无原生 bfloat16 |

这个规模只用于验证实现正确性，不与 Qwen4 tiny 的能力直接比较。

## 这样改的依据是什么？

- **需求来源**：用户 2026-12-13 要求“从头手写一遍 transformer 计划”。用户长期目标是模块化与并行结构（见工作区记忆：模块化定义为卷积核意义上的模块），需要先建立一个完全可控制、可消融的 Transformer 基线。
- **项目规则**：`AGENTS.md` 要求每次修改在 `.plan/` 下新建记录；用户级记忆要求每次改代码前写变更计划并随代码提交推送。本文件先于任何代码创建。
- **已有实现证据**：`New_Model/qwen4_mini/common.py` 已建立 tiny/small 预设，实测 tiny 约 7300 万参数、batch=2/seq=512 时显存峰值 4.87GB；`check_grads.py` 已实现 A–F 六类检查。新计划沿用这套验收思路，但改用完全手写的模型，避免库实现遮蔽细节。
- **技术取舍**：前向全部手写、反向交给 autograd，是为了同时获得“每个变换可见”和“梯度正确可验证”。如用户要求，可在阶段 2 后追加纯 NumPy 手写反向版本作为数值教学对照，但不作为主线。
- **范围依据**：`base_config/config.json` 显示的 Qwen4 结构含 256 专家、线性注意力、词组表与索引器等复杂组件；先实现标准 decoder-only Transformer，再逐步替换，比直接复刻 Qwen4 更能定位问题。

## 遗留事项

- 本计划只新增计划文件，没有新增或修改任何代码。
- 阶段 0 的解释器路径需用实际 `where python` 结果确认后再写代码。
- 是否使用字符级还是 BPE，在开始阶段 3 前根据训练目标确定；默认先用字符级。
- 手写反向的纯 NumPy 版本是否纳入，等阶段 2 验收后决定。
