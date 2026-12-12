# qwen4_mini 使用说明

本目录有两样东西，用途不同，不要混淆：

| | 2-bit 量化模型 | tiny 模型 |
| --- | --- | --- |
| 是什么 | 官方训练好的 Qwen4-35B-A3B，压缩到 2-bit | 按 Qwen4 结构缩小到约 7300 万参数的空模型 |
| 权重 | 已训练，可以直接对话 | 随机数，没有训练过 |
| 怎么用 | 用启动脚本启动，在浏览器里对话 | 用 Python 建模和训练，用于结构改造实验 |
| 说明 | 见本文件 | 见 `.plan/2026-12-12-qwen4-mini-tiny-preset.md` |

本文件讲的是 2-bit 量化模型的用法。

## 一、目录里有什么

| 路径 | 内容 | 是否进入 git |
| --- | --- | --- |
| `start_qwen4_2bit.bat` | 启动脚本 | 是 |
| `quantized/UD-IQ2_XS/` | 两个模型文件，合计约 24.5GB，另有一份模型说明 | 否（文件太大） |
| `runtime/llama.cpp/` | 推理程序 llama.cpp，约 770MB | 否 |
| `base_config/`、`model/`、`common.py`、`check_grads.py`、`fd_probe.py` | tiny 模型的配置、建模代码和检查脚本 | 尚未纳入 |

## 二、启动

1. 关闭占内存较多的程序。本机可用内存偏少时启动会很慢。
2. 双击 `start_qwen4_2bit.bat`。
3. 等窗口里出现 `listening on http://127.0.0.1:9931` 这一行，一般需要 10 到 20 秒。
4. 保持这个窗口开着。关掉窗口，服务就停了。

启动脚本实际执行的命令如下，参数含义见第五节：

```
runtime\llama.cpp\llama-server.exe --model quantized\UD-IQ2_XS\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --load-mode mmap --lazy-mode on -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU --moe-cache-mib 4096 --host 127.0.0.1 --port 9931 -c 4096 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

## 三、对话

用浏览器打开 http://127.0.0.1:9931 ，在输入框里输入问题，发送即可。

- **第一次提问要等一会儿。** 启动后的第一个请求约需 1 分钟，之后恢复正常。
- **界面上两个数字的含义。** 速度（tokens/s）是每秒生成多少个词元，稳定后约为 16 到 19。ETA 是预计还需要多少秒生成完，由剩余长度和当前速度估算，会随生成过程变化。
- **只能输入文字。** 视觉编码器没有下载，目前不能识别图片。
- **默认开启思考模式。** 模型会先输出思考过程，再给出回答。回答较长的问题时等待时间会明显变长。

本机实测数据（RTX 2070，8GB 显存；i7-9750H；32GB 内存）：

| 项目 | 结果 |
| --- | --- |
| 启动到可以对话 | 约 10 到 20 秒 |
| 显存占用 | 约 6.7GB |
| 进程内存占用 | 约 10GB |
| 生成速度（稳定后） | 约 16 到 19 个词元每秒 |
| 首次请求 | 约 54 秒 |

## 四、停止

在启动窗口里按 Ctrl+C 停止模型。如果窗口提示按任意键，按任意键后窗口关闭。也可以直接关闭启动窗口。

## 五、用程序调用

服务启动后，本机其他程序可以向 `http://127.0.0.1:9931/v1/chat/completions` 发送请求，接口格式与 OpenAI 的对话接口兼容。服务只监听本机地址，局域网里的其他电脑访问不到。

### 关闭思考模式

在 Git Bash 或 Linux 的终端里执行：

```
curl http://127.0.0.1:9931/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"用一句话介绍你自己。\"}],\"max_tokens\":200,\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"min_p\":0.0,\"presence_penalty\":1.5,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
```

关闭思考时，采样参数用 `temperature 0.7`、`top_p 0.8`、`presence_penalty 1.5`。

### 开启思考模式（默认）

```
curl http://127.0.0.1:9931/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"一个水池有进水管和出水管。单开进水管6小时注满，单开出水管9小时放空。两管同时打开，从空池开始，多少小时注满？\"}],\"max_tokens\":2000,\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.0,\"chat_template_kwargs\":{\"enable_thinking\":true}}"
```

开启思考时，采样参数用 `temperature 1.0`、`top_p 0.95`，不加 `presence_penalty`。`max_tokens` 是生成长度的上限，思考模式要设得大一些，否则可能在思考阶段就用完。

### Python 调用

只用到 Python 标准库，不需要安装其他包。用装有相关库的 Python 3.12 运行：`C:/Users/Peopl/AppData/Local/Programs/Python/Python312/python.exe`。

```python
import json
import urllib.request

def ask(question, thinking=False):
    payload = {
        "messages": [{"role": "user", "content": question}],
        "top_k": 20,
        "min_p": 0.0,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if thinking:
        payload.update({"temperature": 1.0, "top_p": 0.95, "max_tokens": 2000})
    else:
        payload.update({"temperature": 0.7, "top_p": 0.8,
                        "presence_penalty": 1.5, "max_tokens": 200})
    req = urllib.request.Request(
        "http://127.0.0.1:9931/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content")

print(ask("用一句话介绍你自己。"))
print(ask("9.11 和 9.9 哪个大？", thinking=True))
```

## 六、修改参数

要改参数，编辑 `start_qwen4_2bit.bat` 中 `runtime\llama.cpp\llama-server.exe` 开头的那一行，保存后重新启动。

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `--port` | 9931 | 服务端口。端口被占用时改成别的数字，浏览器地址里的端口也要相应修改 |
| `-c` | 4096 | 上下文长度，即一次对话中问题和历史回答的总长度上限。加长会占用更多显存 |
| `--moe-cache-mib` | 4096 | 在显存里留给专家缓存的容量。没有这一项时，生成速度只有约 2.6 个词元每秒 |
| `--cpu-moe` | 无 | 让路由专家留在系统内存中计算。去掉后显存会被占满，服务可能卡住 |
| `--temp`、`--top-p`、`--top-k`、`--min-p` | 见启动命令 | 网页对话使用的采样参数 |

不要去掉 `--cpu-moe`，也不要改动 `--load-mode`、`--lazy-mode` 和 `-ot` 三项。2026-12-12 按 Unsloth 文档的原始命令启动时，显存被占到约 7.9GB，第一个请求 5 分钟内没有处理任何内容。

## 七、常见问题

**双击脚本后窗口一闪就关了。**
检查 `quantized\UD-IQ2_XS\` 下的两个 `.gguf` 文件和 `runtime\llama.cpp\llama-server.exe` 是否都在。脚本最后一行是暂停命令，正常情况下窗口不会自动关闭。

**启动很久都没准备好。**
多半是可用内存不足。本机可用内存在不同时间点为 7 到 18GB 不等，可用内存偏少时启动会明显变慢。关闭占内存较多的程序后重试。

**第一次提问等了将近 1 分钟。**
正常现象。模型用到的专家第一次被复制到显存缓存，之后的请求恢复正常速度。

**浏览器打不开页面。**
确认启动窗口还开着，并且窗口里已经出现监听地址的提示。

**模型能看图吗。**
不能。视觉编码器（`mmproj-BF16.gguf`）没有下载，目前只能处理文字。

## 八、相关说明

- 模型规格、文件清单与校验值、量化质量数据、量化的具体内容：`quantized/UD-IQ2_XS/README.md`
- 变更记录：仓库根目录 `.plan/2026-12-12-run-qwen4-2bit-locally.md`

## 九、资料地址清单

| 序号 | 资料 | 地址 | 主要内容 |
| --- | --- | --- | --- |
| 1 | Unsloth：Qwen4-35B-A3B 运行指南 | https://unsloth.ai/docs/models/qwen4 | 各档位的内存需求和精度对比、运行命令、更换词组嵌入表的方法 |
| 2 | Unsloth：动态量化方法说明 | https://unsloth.ai/docs/basics/dynamic-3.0-ggufs | 动态量化的思路、校准数据、各格式的含义和评测结果 |
| 3 | 模型文件仓库（Hugging Face） | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | 各档位 GGUF 模型文件的下载入口和仓库说明 |
