# PMV 项目分析报告

复核日期为 2026-12-10，代码基准为 `b11d236`。本文把代码核对、实际复测和待验证事项分开。PMV 原型位于 `New_Model/prototype/`，工作区中的 `qwen4_mini` 属于独立实验。

## 1. 已证实的架构和能力

PMV 的核心由 NumPy 实现。感知模块通过 `encode_to_scene_graph` 输出统一的 `StructuredSceneGraph`，关系推理和 RCVS 共用实体、关系和边界余量。已有测试覆盖视觉 V1、V2、V3 的切换，以及本体感知模块接入。感知任务、推演分支和验证任务可以并行执行。真实开放词汇后端另外依赖 OWL-ViT 和 SAM 2，SAM 2 掩膜由服务层接入。见 [协议](prototype/protocol.py)、[引擎](prototype/engine.py)和[服务](prototype/serve.py)。

当前有两条决策路径。

| 路径 | 实际行为 |
| --- | --- |
| `/predict` 与权重离线评估 | 加载 `TrainablePMVWeights`，使用训练后的实体匹配和分支路由 |
| `/recognize_open`、Visual Genome 评测与规则引擎基准 | 使用 `NextGenModelEngine`。属性匹配、关系查找和 RCVS 决定结果。上下文注意力输出只用于模拟 FFT 负载，训练权重未进入这条路径 |

普通上传的 `/recognize` 直接执行 V2 色块识别并返回场景描述。当前实现验证了感知模块接口的可替换性，也实现了并行规则推演。开放词汇服务能否从训练中获益，仍需实测。见[服务入口](prototype/serve.py)、[权重推理](prototype/evaluate_checkpoint.py)和[规则分支](prototype/modules/parallel_core.py)。

## 2. 训练实现和复测

| 阶段 | 代码核对结果 | 当前代码训练集总准确率 |
| --- | --- | ---: |
| 初始化 | 固定种子初始化 | 19.17% |
| 视觉对齐 | 投影层以原始节点嵌入本身为监督目标，进行恒等回归 | 35.83% |
| 监督模仿 | 更新匹配矩阵 `w_match`，关系注意力的 Q/K/V 矩阵保持初始化值 | 58.33% |
| 分支路由 | 枚举四条分支，按手写规则打奖励，计算组内相对优势，再更新 softmax 路由矩阵 | 100.00% |

阶段三确实有策略梯度更新。其训练枚举分支，没有从策略采样推理轨迹，也没有 KL 项。路由特征与奖励规则部分依赖相同谓词，因此同一批 120 条合成样本上的阶段分数只能描述拟合过程。见 [训练实现](prototype/trainer.py)。

- 在临时目录重训两次，两个 NPZ 逐字节相同，并与核查开始时的工作区权重相同。
- Git 提交版训练报告的总准确率为 17.50%、35.83%、56.67%、98.33%。提交版权重与本次重训权重的 `w_match` 最大绝对差为 0.4288。这证实了提交产物与当前代码重训结果存在版本差异。仅凭这些比较，无法判断当时提交的 JSON 和 NPZ 是否来自不同训练运行。
- 提交版和重训版分别在 60 条独立种子的合成留出样本上取得 100% 准确率、0% 临界误接受率。留出样本与训练样本共享场景生成机制，也未区分这两份权重。见 [留出集与评估](prototype/evaluate_checkpoint.py)。
- 规则引擎的严格分支余量阈值是 0.05，训练和权重评估路径使用 0.055。增量样本保存了 `selected_strategy`，当前损失没有读取它。增量接受条件允许指标持平，使用与训练同源的基准；训练入口默认读取 `replay_seed.jsonl`，服务默认写 `replay_live.jsonl`。已有报告的指标持平，单凭这些指标无法判断权重是否变化或特定失败是否改善。见 [路由与回放](prototype/trainer.py)和[服务回放路径](prototype/serve.py)。

## 3. 评测结果及适用范围

| 评测 | 已核实结果 | 适用范围 |
| --- | --- | --- |
| 单元测试与服务自检 | 此前实跑 13 项测试及 6 项自检通过 | 服务自检覆盖预设和内置示例 |
| 分支并行基准 | 本次复测 4 路为 2.39 倍，1 路为 1.01 倍 | 比较相同分支数的串行与并行推演时间，包含合成 FFT 负载 |
| Visual Genome 方向关系 | 仓库报告 608/800，即 76.00% | 标注框路径中，几何吻合数与推理接受数相同，`accepted_without_geometry` 为 0 |
| Visual Genome 语义关系 | 仓库报告总体接受 458/800，几何吻合也为 458；`on` 在全体标注中接受 17/200，满足底边接触规则的 17 条全部接受 | 按关系规则统计已标注样本；现有结果未分离规则和 RCVS 各自的收益 |
| OWL-ViT 检测框对照 | 仓库报告涉及 15 张图、32 条关系，标注框接受 21 条，检测框接受 12 条，两端类别均检出 17 条 | 检测框报告使用独立字段，只支持小样本对照 |

标注评测按文件顺序取满足条件的样本至各关系配额。方向报告已有顶层 `misses`，各关系明细缺少当前代码输出的 `misses` 与 `agreed_and_accepted`。语义报告已有这两个字段。检测框报告使用另一套结构。见[评测代码](prototype/scene_graph_eval.py)、[方向报告](prototype/checkpoints/visual_genome_relation_report.json)、[语义报告](prototype/checkpoints/visual_genome_semantic_report.json)和[检测框对照](prototype/checkpoints/visual_genome_detector_box_report.json)。

## 4. 已确认的问题

| 证据 | 问题 |
| --- | --- |
| 最小样例复现 | V3 对两个置信度相同且重叠的框产生双向 `occludes`，两个实体都被标记为遮挡。 |
| 最小样例复现 | 融合场景图与推演入口都调用跨模态绑定。绑定不可幂等，示例中的两条 `near_to` 边变成四条，注意力偏置对重复边累加。 |
| 公式核对 | 容限为 0.12 时，报告给出半径约 0.346。根据代码使用的误差界，单看容限的半径上限约为 0.0803，关系余量还可能进一步收紧上限。 |
| 代码核对 | V2 会在遮挡补全后改写形状、填充率及置信度，节点嵌入仍使用补全前的输入。遮挡判断依赖外接框中其他物体覆盖的像素数，容易将自然空隙计作遮挡。 |
| 代码核对 | V3 合并输入检测属性时允许覆盖已有同名字段。 |
| 写入路径核对 | 全量训练测试调用固定路径下的训练入口，会覆盖受 Git 跟踪的权重和报告。本次复核的重训在临时目录执行。见 [测试](prototype/tests/test_architecture.py)和[训练入口](prototype/trainer.py)。 |
| 静态检查 | 服务读取 POST 请求体时没有应用层大小上限，GET 预设预测可能写回放，共享的懒加载与回放代码没有显式锁。下载缓存直接写目标文件；流式解析逐块解码 UTF-8。可选依赖文件未固定版本。 |

静态检查中的自然空隙误判、属性覆盖、并发与输入处理需要分别用定向用例验证影响范围。公式核对确认了报告半径的计算偏差，尚未验证不同谓词下误差界对真实图像扰动的适用性。

## 5. 文献核验

- NeuroRule 有 CVPR 2026 正式材料，HiTaB 有 PMLR 2026 正式论文页。两条引用可以保留，并补上可追溯来源。 [NeuroRule](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zarar_NeuroRule_Bridging_Vision_CVPR_2026_supplemental.pdf) · [HiTaB](https://proceedings.mlr.press/v331/entesari26a.html)
- Dual-Group Exploration 有 EMNLP 2026 Findings 正式记录，NeSyVQA 有 IEEE Access 的论文出版记录。OmniSG 找到了公开项目仓库，本次未确认其正式论文或发表状态。 [Dual-Group Exploration](https://aclanthology.org/2026.findings-emnlp.835/) · [NeSyVQA](https://doi.org/10.1109/ACCESS.2025.3645220) · [OmniSG](https://github.com/scene-graph/OmniSG)
- RAPID、SCOPE、SG-VLM 和 R1-VL 的题名与 arXiv 编号已核实。综述对每篇论文的方法细节、限制和与 PMV 的比较尚未逐条核验。 [RAPID](https://arxiv.org/abs/2506.04559) · [SCOPE](https://arxiv.org/abs/2510.12974) · [SG-VLM](https://arxiv.org/abs/2509.11862) · [R1-VL](https://arxiv.org/abs/2503.12937)

## 6. 待验证和下一步

1. 统一训练、评估和服务的分支判定与阈值。对同一服务入口和同一批场景图比较初始权重、训练权重和关闭注意力的结果，检查候选排序及最终判定。
2. 在按原图独立划分、含负例的真实数据上复测。分别跑标注框和检测框，测检出率、正确接受率、误接受率和有正确候选却选错的比例。此次未重跑完整 Visual Genome、真实 OWL-ViT/SAM 2 链路及端到端延迟。
3. 将训练测试输出移入临时目录。让回放纠正进入训练目标，用独立留出集验证目标失败样本改善且旧场景通过回归，再发布增量权重。
4. 服务并发和输入处理的影响、TeX 编译、其余综述引用与论文对照仍待专项验证。本次仅记录并修订核查结论，未改动实现、评测数据或权重。
