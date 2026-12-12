# 为下载的 2-bit 量化模型补充说明文件

## 为什么要改，要解决什么问题？

`New_Model/qwen4_mini/quantized/UD-IQ2_XS/` 里只有两个模型文件，没有任何说明。需要一份文件写清楚这是什么模型、两个文件各是什么、需要多少内存、如何运行，以及它和 tiny 模型的区别，避免两者混淆。

同时更正上一份记录 `2026-12-12-download-qwen4-2bit-quant.md` 中的一处不准确表述。

## 怎么改？

- 新增 `New_Model/qwen4_mini/quantized/UD-IQ2_XS/README.md`，内容包括：模型规格、文件清单与校验值、内存需求和质量数据、运行命令、与 tiny 模型的区别、资料来源。
- 该目录已在 `.gitignore` 中忽略，说明文件通过 `git add -f` 单独加入版本控制，两个模型文件仍然不提交。
- 更正 `2026-12-12-download-qwen4-2bit-quant.md` 的“质量提示”一条：原文写的是 1-bit 和 2-bit 档位都被标注为容易重复和循环。核对 Unsloth 文档后，被点名的是 `UD-IQ1_S`、`UD-IQ1_M` 和 `UD-IQ2_XXS` 三档，本目录的 `UD-IQ2_XS` 不在其中。已改为准确表述。
- 没有改动任何代码。

## 这样改的依据是什么？

- **需求来源**：用户在 2026-12-12 要求在模型目录中增加一份介绍该模型的说明文件。
- **模型规格**：取自 `unsloth/Qwen4-35B-A3B-GGUF` 仓库的说明文件和官方 `base_config/config.json`。
- **文件大小与校验值**：取自 Hugging Face 仓库文件接口，并与下载后在本机计算的 SHA-256 比对一致。
- **内存需求和质量数据**：取自 Unsloth 的 Qwen4 运行文档（https://unsloth.ai/docs/models/qwen4 ）。
- **运行命令**：取自同一份文档，原命令针对 4-bit 的 `UD-Q4_K_XL`，这里只把文件名换成 2-bit 的文件名，尚未在本机验证，说明文件中已注明。
