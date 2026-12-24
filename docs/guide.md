# 运行指南

[回到项目首页](../README.md) · [English overview](../README.en.md)

所有命令都从仓库根目录执行。评分和资源规划只用 CPU。音频推理与分布式训练需要另外准备模型、数据、运行环境和相应的硬件。

## CPU 示例

使用 Python 3.12 创建独立环境。[依赖清单](../requirements.txt)只列出 CPU 示例、配置解析和测试所需的包。

| 平台 | 创建环境 | 激活环境 |
| --- | --- | --- |
| Linux / macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

```bash
python -m pip install -r requirements.txt
python examples/score_turn.py --probe-successes 1
python examples/score_turn.py --probe-successes 4
python -m unittest discover -s tests -v
```

### 如何读懂输出

[示例](../examples/score_turn.py)给出四条模拟回答的判定结果，调用训练使用的 [`score_group`](../code/OPCR-FULL/src/opcr_full/rollout/scoring.py)。它不生成语音，也不访问在线模型。

对于需要探测自主能力的任务，先禁用委派，将四次独立尝试的成功比例记为 `p_hat`。再对允许委派的四条候选轨迹评分。示例选择 [`verified_handoff_v2`](../code/OPCR-FULL/src/opcr_full/rewards/world.py)，参数为 `alpha = 0.5`、`lambda_cost = 0.1`。

```text
R_main = S + 0.5 × (1 − p_hat) × H − 0.1 × N
```

`S` 表示最终任务是否成功，`H` 表示是否有一次经验证的有效委派，`N` 是实际计入成本的调用次数。即使调用多次，委派奖励最多计一次。

| 模拟回答 | 自主答对 1/4 | 自主答对 4/4 |
| --- | ---: | ---: |
| 直接答对 | 1.000 | 1.000 |
| 有效委派一次，答对 | 1.275 | 0.900 |
| 委派一次，结果未起作用，答对 | 0.900 | 0.900 |
| 直接答错 | 0.000 | 0.000 |

`Reward` 是主奖励，`Advantage` 表示回答在同一组中的相对表现。真实训练还可在成功的回答之间用[交互信号](../code/OPCR-FULL/src/opcr_full/rewards/interaction.py)微调优势值。它观察的是 80 毫秒一帧的文本通道事件，无法直接衡量用户听到声音前的延迟。

### 查看训练资源分配

先设置源码路径。Linux 和 macOS 使用 `export PYTHONPATH=code/OPCR-FULL/src`，PowerShell 使用 `$env:PYTHONPATH = "code/OPCR-FULL/src"`。

```bash
python -m opcr_full.cli --config examples/plan.yaml plan
```

命令读取[示例配置](../examples/plan.yaml)，检查资源约束并打印 `"training_launched": false`。它不加载模型、联网或启动训练。配置中的路径和超参数用于演示，不能用于复现实验。

## 音频推理

[`run_audio_inference.py`](../inference_voicechat/run_audio_inference.py) 离线读取一批音频，使用 VoiceChat 前端生成文本。脚本不加载语音合成分支。可以先用 `python inference_voicechat/run_audio_inference.py --help` 查看参数。

### 准备本地资源

| 路径 | 需要提供的内容 |
| --- | --- |
| `models/NVIDIA-NemotronLabs-VoiceChat-11B/` | 匹配的 `config.json` 与 `model.safetensors` |
| `inference_voicechat/runtime_assets/VoiceChat-Nemotron-Native/` | 与权重匹配的 Nemotron-H 本地配置及分词资源 |
| `Speech/nemo/collections/speechlm2/models/` | 兼容的 NeMo 源码树，包含 `duplex_stt_model.py` |
| `data/AgentChat/` | 自备音频与 `audio_manifest.jsonl` |

推理环境需提供匹配的 PyTorch、torchaudio、Transformers、Accelerate、safetensors、SoundFile 和 NeMo 依赖。Transformers 需包含 `NemotronHConfig`、`NemotronHForCausalLM` 和 `DynamicCache`。脚本使用 `torch.cuda` 设备接口和 BF16，并启用离线加载。请先核对 [NeMo 兼容层](../inference_voicechat/nemo_ppu_compat.py)与本地源码的导入语句。

### 从一条音频开始

清单每行是一个 JSON 对象。下例中的路径相对仓库根目录，时长单位为秒。用自己的音频、实际时长和唯一 ID 替换示例值。

```json
{"id":"turn-001","category":"dialogue","audio_path":"data/AgentChat/turn-001.wav","duration_seconds":3.2}
```

资源就绪后，运行单条推理。

```bash
python inference_voicechat/run_audio_inference.py --manifest data/AgentChat/audio_manifest.jsonl --output outputs/predictions.jsonl --device cuda:0 --limit 1
```

结果写入 `outputs/predictions.jsonl`，其中 `prediction` 是回复文本，`finish_reason` 是停止原因。加载报告和进度记录保存在同目录的 `.load.json` 与 `.status.json` 文件里。重复执行时会跳过输出中已有的 ID，更换权重或提示词后请使用新输出文件。

## 训练与验证

[训练入口](../code/OPCR-FULL/src/opcr_full/cli.py)区分 `plan`、`validate`、`launch` 与 `stop`。完整训练使用两台各有 8 张 GPU 的节点，其中 8 张用于 FSDP 训练，5 张用于策略采样，2 张用于评判，1 张运行冻结参考模型。训练更新前端全部参数，保留原有 TTS。

公开代码不含以下实验资源。

- **数据与权重**。训练集采用 [`grpo_turn_v1`](../code/OPCR-FULL/src/opcr_full/data/loader.py) 格式，需提供音频、训练清单、对应校验值、初始策略权重和本地评判模型。推理清单与训练清单结构不同。
- **提示模板**。需提供 `DPO/prompt_v2.py`，以及 `code/OPCR-FULL/src/opcr_full/judging/prompt_templates/` 下的 `backbrain.md`、`handoff.md` 和 `grounding.md`。
- **运行配置**。需根据环境提供完整的 `code/OPCR-FULL/configs/train.yaml`、共享存储、节点信息与验证材料。现有[启动器](../code/OPCR-FULL/src/opcr_full/runtime/cluster.py)面向阿里云 PAI-DLC，依赖本机已授权的阿里云 CLI、WebSockets 和远程 Python 环境。执行 `launch` 会启动远程计算任务。

初次阅读可以从[输入边界](../code/OPCR-FULL/src/opcr_full/data/schema.py)、[同策略采样](../code/OPCR-FULL/src/opcr_full/rollout/collector.py)和[组内优势](../code/OPCR-FULL/src/opcr_full/rewards/advantages.py)入手，再看[训练循环](../code/OPCR-FULL/src/opcr_full/training/loop.py)如何串起采样、更新与保存。
