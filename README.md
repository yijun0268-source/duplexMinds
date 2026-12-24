<h1 align="center">DuplexMinds</h1>

<p align="center"><strong>全双工语音智能体如何判断何时接话、何时停下、何时委派任务？</strong></p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4">下载 4K 原片</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="docs/guide.md">运行指南</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml"><img src="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml/badge.svg" alt="CPU 示例和测试状态"></a>
</p>

用户在助手说话时插了一句“嗯”，助手应该继续。如果用户接着说“等等，我没有鸡蛋了”，助手就该停下来，换一道菜。DuplexMinds 研究语音智能体怎样听出这种区别，以及什么时候需要把任务交给另一个模型。

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4">
    <img src="docs/media/blue-hour.gif" width="920" alt="用户用语音要求制作 Blue Hour 爵士音乐会网页，助手委派任务并展示带购票按钮的页面">
  </a>
  <br>
  <sub>03:48 · 用一句话制作 Blue Hour 音乐会网页</sub>
</p>

## 演示视频

**04:47** &nbsp; [下载 720p 视频 · 19 MB](https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4) &nbsp;·&nbsp; [下载 4K 原片 · 98 MB](https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4) &nbsp;·&nbsp; [素材说明与校验值](docs/media/README.md)

| 时间 | 场景 | 可以观察什么 |
| :--- | :--- | :--- |
| 00:00 | 巴黎问答 | 对比直接回答首都问题与委派查询天气时的消息流。 |
| 00:33 | 临时换菜 | 用户先附和，再打断并更正食材，助手调整了做法。 |
| 01:14 | 轮次对比 | 用同一段语音对比 Kimi-Audio-7B-Instruct 和 DuplexMinds 如何处理“只说夏天的月份”。 |
| 02:29 | 时间与预算 | 倒推出发时间，再把三人午餐改成四人分摊。 |
| 03:40 | Blue Hour 音乐会 | 从语音需求生成网页，再导出 PDF 海报。 |
| 04:09 | 票房与排练 | 查看售票表、比较各场销量，并把排练时间向后改一小时。 |

视频为剪辑回放，使用合成的用户语音和录制的模型回复，缩短了等待时间。电脑任务在本地演示，没有实际购票或修改外部日历。

## 工作原理

**Frontbrain** 处理语音和对话节奏。它可以直接回答，也可以通过独立的函数通道向 **Backbrain** 委派任务，收到结果后再组织回复。训练时，OPCR 用同一策略在禁止委派时的表现，估计它独立解决问题的能力。

| 想了解的问题 | 对应实现 |
| --- | --- |
| 如何区分附和与打断？ | [交互评分](code/OPCR-FULL/src/opcr_full/rewards/interaction.py)按帧检查是否继续说话、何时停止。 |
| 什么时候委派值得付出代价？ | [采样](code/OPCR-FULL/src/opcr_full/rollout/collector.py)和[组内评分](code/OPCR-FULL/src/opcr_full/rollout/scoring.py)比较自主作答与允许委派时的结果。 |
| 怎样把反馈用于训练？ | [优势计算](code/OPCR-FULL/src/opcr_full/rewards/advantages.py)以任务结果为主，再由 [FSDP 训练器](code/OPCR-FULL/src/opcr_full/training/trainer.py)更新前端策略。 |
| 如何从音频得到文本回复？ | [VoiceChat 离线推理](inference_voicechat/run_audio_inference.py)读取音频清单并输出预测文本。 |

## 快速上手

用 **Python 3.12** 在 CPU 上运行一个评分实验。无需显卡、模型权重或音频数据。

```bash
git clone https://github.com/yijun0268-source/duplexMinds.git
cd duplexMinds
python -m pip install -r requirements.txt
python examples/score_turn.py --probe-successes 1
python examples/score_turn.py --probe-successes 4
```

两次实验使用相同的四条模拟回答，只改变前端独立答对的次数。

| 自主答对次数 | 直接答对 | 有效委派一次后答对 | 哪种得分更高 |
| :---: | ---: | ---: | --- |
| 1 / 4 | 1.000 | 1.275 | 有效委派 |
| 4 / 4 | 1.000 | 0.900 | 直接回答 |

这些数字来自[评分示例](examples/score_turn.py)，用于解释奖励机制。查看[运行指南](docs/guide.md)了解公式、测试方法、音频清单格式和训练配置。

> [!NOTE]
> 本次开源包含 VoiceChat 音频到文本推理和 OPCR 全参数前端训练代码。模型权重、训练数据、部分提示模板、语音合成服务与视频中的桌面应用未随仓库发布。完整推理和训练需自行准备[相应资源](docs/guide.md#音频推理)。

## 参与和许可

欢迎通过 [Issues](https://github.com/yijun0268-source/duplexMinds/issues) 提交问题或复现记录。修改代码后可运行 `python -m unittest discover -s tests -v` 检查示例与核心行为。请勿在日志中包含密钥或私人录音。

原创代码采用 [MIT 许可证](LICENSE)。演示视频与动图不在代码许可范围内。第三方模型、数据和依赖遵循各自的许可。
