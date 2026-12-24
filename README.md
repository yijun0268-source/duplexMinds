<h1 align="center">DuplexMinds</h1>

<p align="center"><strong>让全双工语音智能体学会何时独立作答，何时委派任务</strong></p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="#演示视频">观看演示</a> ·
  <a href="#delegaterl">DelegateRL</a> ·
  <a href="#自适应训练数据">训练数据</a> ·
  <a href="#实时交互评测">评测结果</a> ·
  <a href="#快速上手">快速上手</a>
</p>

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml"><img src="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml/badge.svg" alt="CPU 示例和测试状态"></a>
</p>

在演示中，语音智能体直接回答了“法国的首都是哪里”这个问题。用户追问巴黎此刻的气温时，它把查询交给后脑，拿到结果后继续回答。**如果前脑在训练中学会了独立解决某类任务，它还会像过去一样请求帮助吗？**

DuplexMinds 研究全双工语音智能体的**前后脑协作**。前脑（Frontbrain）负责听、说和把握接话时机，后脑（Backbrain）协助解决复杂任务。我们用 **DelegateRL** 根据前脑当前的独立解题能力调整委派奖励，再根据历史成功与失败记录，决定下一轮训练要补充哪些任务。

## 演示视频

https://github.com/user-attachments/assets/f571a1a3-5d7c-421e-9412-0f49e3118f95

**04:47** &nbsp; [下载 720p 视频 · 19 MB](https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4) &nbsp;·&nbsp; [下载 4K 原片 · 98 MB](https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4) &nbsp;·&nbsp; [素材说明与校验值](docs/media/README.md)

<details>
<summary>展开视频章节，从巴黎问答到制作音乐会网页</summary>

| 时间 | 场景 | 观察重点 |
| --- | --- | --- |
| 00:00 | 巴黎问答 | 直接回答首都问题，再委派查询天气。 |
| 00:33 | 临时换菜 | 用户说“嗯”时继续讲解，听到“没有鸡蛋了”后停下并修改食谱。 |
| 01:14 | 轮次对比 | 对比 Kimi-Audio-7B-Instruct 和 DuplexMinds 如何处理同一句“等等，只说夏天的月份”。 |
| 02:29 | 时间与预算 | 倒推出发时间，再把三人午餐改成四人分摊。 |
| 03:40 | Blue Hour 音乐会 | 根据语音要求制作网页，再导出 PDF 海报。 |
| 04:09 | 票房与排练 | 比较各场售票量，再把排练时间推迟一小时。 |

</details>

视频使用合成的用户语音和录制的模型回复，剪辑时缩短了等待时间。电脑任务在本地演示，没有实际购票或修改外部日历。下文的延迟数据来自团队评测。

## DelegateRL

**过度委派会增加等待时间和计算成本，勉强自答又可能让任务失败。** 固定的监督微调（SFT）示范会保留采集时的委派选择。只按最终答案正误打分的组相对策略优化（GRPO），则会给“自己答对”和“请后脑帮忙后答对”相同的奖励。

DelegateRL（Capability-Calibrated Reinforcement Learning for Task Delegation）用同一道题、同一版前脑权重，比较两种条件下的表现。

1. **测量自主能力。** 对需要探测的任务 $x$，禁用后脑，独立尝试 $K$ 次。用成功比例 $\hat p_t(x)$ 估计前脑在当前训练阶段独立完成这道题的能力。
2. **允许自主选择。** 开放后脑，采样 $G$ 条候选轨迹。前脑可以直接回答，也可以通过函数通道委派任务，收到反馈后继续回答。公开配置中 $K=4$ 且 $G=4$。
3. **校准奖励。** 结合任务结果、委派带来的收益和调用成本，为候选轨迹打分。通过 GRPO 更新前脑后，再用新策略测量自主能力。

$$
R_i = S_i + \alpha d_i \bigl(S_i - \hat p_t(x)\bigr) - \lambda N_i
$$

在[基础奖励](DuplexMinds/src/opcr_full/rewards/world.py)中，任务成功时 $S_i=1$，失败时为 0。后脑调用次数记为 $N_i$，发生委派时 $d_i=1$，否则为 0。系数 $\alpha$ 控制委派收益的权重，每次调用扣除 $\lambda$。

**两条路径都答对时，委派一次比直接回答多得多少分？** 差值为 $\alpha (1-\hat p_t(x))-\lambda$。前脑越能独立答对，委派的额外收益就越小。

![前脑独立答对的次数从 0 次增加到 4 次时，有效委派一次后答对的奖励从 1.400 降至 0.900，自主答对始终为 1.000。](docs/media/delegaterl-zh.svg)

图中使用 [CPU 示例](examples/score_turn.py)的参数。示例采用 [`verified_handoff_v2`](DuplexMinds/src/opcr_full/rollout/scoring.py)，额外检查后脑是否返回了足以解决任务的信息。只有经过验证的有效委派才获得一次奖励，每次调用仍计入成本。

<details>
<summary>训练方法对比</summary>

下表比较本项目讨论的训练设定。固定偏好对可以覆盖委派过多和委派不足两类错误，但偏好标签不会随当前模型更新。

| 方法 | 在线训练 | 同时处理过度委派与委派不足 | 按当前能力校准奖励 | 按历史表现调整数据 |
| --- | :---: | :---: | :---: | :---: |
| DPO（固定偏好对） | — | ✓ | — | — |
| SFT（固定示范） | — | — | — | — |
| GRPO（仅看正误） | ✓ | — | — | — |
| DelegateRL | ✓ | ✓ | ✓ | — |
| **DuplexMinds 完整方法** | ✓ | ✓ | ✓ | ✓ |

在训练数据选择上，教师–学生课程学习（TSCL）根据学习进度调整任务比例，SENTINEL 从任务表现和失败轨迹中构造新任务。对于前后脑协作，我们还需要判断哪一步出了错，以及当时是否有必要委派。

</details>

## 自适应训练数据

我们构建了覆盖世界知识问答、原生工具调用和前后脑协作的语音数据集。一个会话可以包含多个助手回合。

| 任务类型 | 会话数 | 助手回合数 | 用户语音（小时） |
| --- | ---: | ---: | ---: |
| 世界知识问答 | 24,227 | 24,227 | 52.65 |
| 原生工具调用 | 14,805 | 23,167 | 55.74 |
| 前后脑协作对话 | 10,000 | 29,900 | 68.47 |
| **合计** | **49,032** | **77,294** | **176.86** |

低频任务容易被大量常见样本淹没。完整方法每隔 **10 个训练检查点**，用 Qwen4 对照成功和失败轨迹，定位薄弱环节。我们针对这些环节补充或重采样任务，再用 DelegateRL 训练前脑，并在新任务上检查成功率与后脑调用次数。

> **一笔运费算了几次？** 三只杯子，每只 5 美元，每单另收 3 美元运费。前脑提取的数量和价格都正确，却算出了 `3 × (5 + 3) = 24` 美元。另一条自主轨迹和后脑协助的轨迹都得到了 `3 × 5 + 3 = 18` 美元。

对照轨迹可以发现，错误出在“按单收费”被理解成了“按件收费”。下一轮可以增加区分这两种计费规则的任务，同时保留前脑独立解题的机会。分析时依次检查**输入信息、规则与关系、推理和委派决策**。

## 实时交互评测

在团队评测的 7 个智能体中，DuplexMinds 的打断后接话率最高，达到 **99.50%**。相较基座 VoiceChat，平均接话延迟从 516.5 毫秒降至 **434.2 毫秒**，减少 82.3 毫秒（约 16%）。用户停顿时和说话时的抢话率分别上升了 1.46 和 1.81 个百分点。

| 智能体 | 打断后接话率 ↑ | 平均接话延迟（毫秒）↓ | 停顿时抢话率 ↓ | 说话时抢话率 ↓ |
| --- | ---: | ---: | ---: | ---: |
| **DuplexMinds** | **99.50%** | 434.2 | 11.68% | 5.45% |
| VoiceChat | 98.50% | 516.5 | 10.22% | **3.64%** |
| PersonaPlex | 89.50% | **225.3** | 39.42% | 14.55% |
| Lychee-FD | 92.50% | 661.6 | 30.66% | 14.55% |
| Haru-4B | 26.00% | 3584.6 | **2.19%** | 14.55% |
| BayLing-Duplex | 81.50% | 2670.9 | 6.57% | 29.09% |
| Moshi | 34.50% | 227.2 | 15.33% | 12.73% |

↑ 越高越好，↓ 越低越好。各列最优值加粗。数据集规模和评测结果由项目团队提供，以下 CPU 示例仅演示奖励计算。

## 快速上手

在 **Python 3.12** 环境中运行以下命令。无需 GPU、模型权重或音频数据。

```bash
git clone https://github.com/yijun0268-source/duplexMinds.git
cd duplexMinds
python -m pip install -r requirements.txt
python examples/score_turn.py --probe-successes 1
python examples/score_turn.py --probe-successes 4
```

两次运行共用四条模拟回答。将自主答对次数从 1 次改为 4 次，观察 `Reward` 列。有效委派后答对的得分会从 **1.275** 降至 **0.900**，直接答对始终得 **1.000**。

### 代码与开源范围

| 入口 | 内容 |
| --- | --- |
| [VoiceChat 离线推理](inference_voicechat/run_audio_inference.py) | 从音频清单生成文本回复。 |
| [OPCR 采样](DuplexMinds/src/opcr_full/rollout/collector.py) · [组内评分](DuplexMinds/src/opcr_full/rollout/scoring.py) | 在同一策略下采集自主探测和自由选择的轨迹，再计算奖励。 |
| [交互评分](DuplexMinds/src/opcr_full/rewards/interaction.py) · [组内优势](DuplexMinds/src/opcr_full/rewards/advantages.py) | 检查接话、附和与打断时的文本帧事件，计算相对优势。 |
| [GRPO 目标](DuplexMinds/src/opcr_full/training/loss.py) · [FSDP 训练器](DuplexMinds/src/opcr_full/training/trainer.py) | 更新前脑全部参数，保留语音合成模块。 |

公开的[训练循环](DuplexMinds/src/opcr_full/training/loop.py)将固定数据打乱后训练一轮。完整方法中的历史轨迹分析和自适应数据生成流程尚未随仓库发布。模型权重、训练数据、部分提示模板、语音合成服务及演示中的桌面应用也需另行准备。详见[运行指南](docs/guide.md)。

## 参与和许可

欢迎通过 [Issues](https://github.com/yijun0268-source/duplexMinds/issues) 提交问题或复现记录。修改代码后可运行 `python -m unittest discover -s tests -v`。请勿在日志中包含密钥或私人录音。

原创代码采用 [MIT 许可证](LICENSE)。演示视频与动图不在代码许可范围内。第三方模型、数据和依赖遵循各自的许可。
