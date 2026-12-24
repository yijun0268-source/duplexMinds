<h1 align="center">DuplexMinds</h1>

<p align="center"><strong>Teaching full-duplex voice agents when to answer directly and when to delegate</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="#demo">Watch demo</a> ·
  <a href="#delegaterl">DelegateRL</a> ·
  <a href="#adaptive-training-data">Data</a> ·
  <a href="#real-time-interaction">Results</a> ·
  <a href="#quick-start">Quick start</a>
</p>

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml"><img src="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml/badge.svg" alt="CPU checks"></a>
</p>

In the opening exchange, the voice agent answers “What’s the capital of France?” directly. When asked for the current temperature in Paris, it delegates the lookup and uses the result in its reply. **What happens when training makes the agent capable of solving a task it once needed help with?**

DuplexMinds pairs a **Frontbrain** that listens, speaks and manages turn-taking with a **Backbrain** that helps with harder tasks. **DelegateRL** adjusts the reward for delegation as the Frontbrain learns. The full method also uses past successes and failures to choose what to train on next.

## Demo

https://github.com/user-attachments/assets/f571a1a3-5d7c-421e-9412-0f49e3118f95

**04:47** &nbsp; [Download 720p · 19 MB](https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4) &nbsp;·&nbsp; [Download 4K · 98 MB](https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4) &nbsp;·&nbsp; [Recording notes and checksum](docs/media/README.md)

<details>
<summary>Video chapters, from questions about Paris to the Blue Hour concert page</summary>

| Time | Scene | What to watch for |
| --- | --- | --- |
| 00:00 | Questions about Paris | Follow a direct answer about the capital and a delegated weather request. |
| 00:33 | A change of ingredients | The agent continues through a backchannel, then stops and revises the recipe. |
| 01:14 | Turn-taking comparison | Kimi-Audio-7B-Instruct and DuplexMinds hear the same mid-sentence correction about summer months. |
| 02:29 | Timing and budgets | Work backward from a train departure and split a lunch bill again when a fourth person joins. |
| 03:40 | Blue Hour | Create a concert landing page and export a PDF poster. |
| 04:09 | Sales and scheduling | Compare ticket sales and move a rehearsal by one hour. |

</details>

The replay combines synthesized user speech with recorded model replies. Editing shortened the waits. Computer tasks ran in a local workspace without purchases or changes to external calendars. The latency figures below come from the team’s evaluation.

## DelegateRL

Calling the Backbrain takes time and compute. Answering without enough information can cause the task to fail. Fixed supervised fine-tuning (SFT) examples preserve the delegation choices made when the data was collected. Group Relative Policy Optimization (GRPO) with a correctness-only reward gives equal credit to two correct answers, even when one needs an extra call.

**DelegateRL** (Capability-Calibrated Reinforcement Learning for Task Delegation) compares two conditions for the same question under the same Frontbrain weights.

1. **Estimate independent performance.** For a task $x$ selected for probing, disable delegation and make $K$ independent attempts. The fraction that succeed, $\hat p_t(x)$, estimates the current policy’s ability to solve this task alone.
2. **Let the Frontbrain choose.** Sample $G$ candidate trajectories with delegation enabled. The Frontbrain can answer directly or send a task through the function channel and use the reply. The published configuration uses $K=4$ and $G=4$.
3. **Calibrate the reward.** Score task success, the benefit of delegation and the cost of calls. After GRPO updates the Frontbrain, the next probes measure the new policy.

$$
R_i = S_i + \alpha d_i \bigl(S_i - \hat p_t(x)\bigr) - \lambda N_i
$$

In the [base reward](DuplexMinds/src/opcr_full/rewards/world.py), $S_i$ is binary task success and $N_i$ counts calls. The indicator $d_i$ is 1 if the agent delegated and 0 otherwise. The coefficient $\alpha$ scales the delegation term, and each call costs $\lambda$.

**If both answers are correct, how much does one call add?** The difference is $\alpha (1-\hat p_t(x))-\lambda$. A call earns less as the Frontbrain gets better at answering independently.

![As successful probes rise from zero to four, the reward for a correct answer after one useful call falls from 1.400 to 0.900. A correct direct answer earns 1.000 throughout.](docs/media/delegaterl-en.svg)

The figure uses the parameters from the [CPU example](examples/score_turn.py). Its `verified_handoff_v2` variant checks whether the Backbrain returned enough information to solve the task. Only a verified useful handoff earns the one-time bonus. Every call still incurs a cost. [Compare the scoring rules](DuplexMinds/src/opcr_full/rollout/scoring.py).

<details>
<summary>Compare training approaches</summary>

These are the specific training setups considered in this project. Fixed preference pairs can cover both overuse and underuse of delegation, but their labels stay fixed as the policy improves.

| Method | Online training | Addresses both errors | Reward tracks current ability | Data adapts to past results |
| --- | :---: | :---: | :---: | :---: |
| DPO with fixed pairs | — | ✓ | — | — |
| SFT with fixed examples | — | — | — | — |
| Correctness-only GRPO | ✓ | — | — | — |
| DelegateRL | ✓ | ✓ | ✓ | — |
| **DuplexMinds, full method** | ✓ | ✓ | ✓ | ✓ |

Teacher–Student Curriculum Learning (TSCL) adjusts the task mix based on learning progress. SENTINEL builds tasks from performance and failure traces. For collaboration, we also need to identify the step that failed and whether the Frontbrain needed help at that point.

</details>

## Adaptive training data

We built a speech dataset spanning world knowledge, native tool calls and collaborative dialogue. A source session can contain several assistant turns.

| Task family | Sessions | Assistant turns | User speech (hours) |
| --- | ---: | ---: | ---: |
| World knowledge | 24,227 | 24,227 | 52.65 |
| Native tool use | 14,805 | 23,167 | 55.74 |
| Frontbrain–Backbrain dialogue | 10,000 | 29,900 | 68.47 |
| **Total** | **49,032** | **77,294** | **176.86** |

Rare tasks can get too little practice. In the full method, Qwen4 compares successful and failed trajectories **every 10 checkpoints**. We add or resample examples for weak skills, train the Frontbrain with DelegateRL, then check success rates and Backbrain calls on new tasks.

> **How many times should shipping be charged?** A customer orders three mugs at &#36;5 each, plus &#36;3 shipping per order. One direct attempt extracts all the numbers correctly but computes `3 × (5 + 3) = 24` dollars. Another direct attempt and a delegated attempt both get `3 × 5 + 3 = 18` dollars.

The comparison isolates a mistake in applying the shipping rule. The next round can give the model more practice distinguishing per-item from per-order charges while letting it solve the task independently. The review examines **input extraction, relationships between values, and reasoning and delegation decisions**.

## Real-time interaction

DuplexMinds had the highest reply rate after an interruption (**99.50%**) among the seven agents in our evaluation. Mean reply delay fell from 516.5 ms for the VoiceChat base model to **434.2 ms**, a reduction of 82.3 ms (about 16%). The rate of cutting in rose by 1.46 percentage points during pauses and by 1.81 points while the user was speaking.

| Agent | Reply after interruption ↑ | Mean delay (ms) ↓ | Cuts in during pauses ↓ | Cuts in during speech ↓ |
| --- | ---: | ---: | ---: | ---: |
| **DuplexMinds** | **99.50%** | 434.2 | 11.68% | 5.45% |
| VoiceChat | 98.50% | 516.5 | 10.22% | **3.64%** |
| PersonaPlex | 89.50% | **225.3** | 39.42% | 14.55% |
| Lychee-FD | 92.50% | 661.6 | 30.66% | 14.55% |
| Haru-4B | 26.00% | 3584.6 | **2.19%** | 14.55% |
| BayLing-Duplex | 81.50% | 2670.9 | 6.57% | 29.09% |
| Moshi | 34.50% | 227.2 | 15.33% | 12.73% |

Higher is better for ↑ and lower is better for ↓. Bold values mark the best result in each column. The project team provided the dataset counts and evaluation results. The CPU example below demonstrates reward calculation only.

## Quick start

Run the scoring example on a CPU with **Python 3.12**. No model weights, audio files or GPU are needed.

```bash
git clone https://github.com/yijun0268-source/duplexMinds.git
cd duplexMinds
python -m pip install -r requirements.txt
python examples/score_turn.py --probe-successes 1
python examples/score_turn.py --probe-successes 4
python -m unittest discover -s tests -v
```

The two runs hold four synthetic candidate verdicts fixed. Check the `Reward` column as the number of successful probes rises from one to four. The reward for a correct answer after a useful handoff drops from **1.275** to **0.900**, while a correct direct answer stays at **1.000**.

## Inference and training

| Entry point | What it does |
| --- | --- |
| [VoiceChat inference](inference_voicechat/run_audio_inference.py) | Reads an audio manifest and produces text replies. |
| [OPCR collector](DuplexMinds/src/opcr_full/rollout/collector.py) and [group scoring](DuplexMinds/src/opcr_full/rollout/scoring.py) | Samples independent probes and candidate trajectories under the same policy and scores the results. |
| [Interaction scoring](DuplexMinds/src/opcr_full/rewards/interaction.py) and [group advantages](DuplexMinds/src/opcr_full/rewards/advantages.py) | Checks turn-taking, backchannels and interruptions in text frames and computes relative advantages. |
| [GRPO objective](DuplexMinds/src/opcr_full/training/loss.py) and [FSDP trainer](DuplexMinds/src/opcr_full/training/trainer.py) | Updates the full Frontbrain while preserving the speech synthesis module. |

The published [training loop](DuplexMinds/src/opcr_full/training/loop.py) runs one shuffled pass over a fixed dataset. The full method’s historical trajectory analysis and adaptive data generation pipeline are outside this release. Model weights, training data, some prompt templates, the speech synthesis service and the desktop application in the video are also excluded. The dependencies in `requirements.txt` cover the CPU example, tests and resource planner.

<details>
<summary><strong>Offline audio-to-text inference</strong></summary>

Prepare a compatible PyTorch, torchaudio, Transformers, Accelerate, safetensors, SoundFile and NeMo environment with BF16 support through the CUDA device interface. The model loader uses native Nemotron-H classes and a [NeMo compatibility shim](inference_voicechat/nemo_ppu_compat.py). It loads files offline.

| Location | Required assets |
| --- | --- |
| `models/NVIDIA-NemotronLabs-VoiceChat-11B/` | Matching `config.json` and `model.safetensors` |
| `inference_voicechat/runtime_assets/VoiceChat-Nemotron-Native/` | Native Nemotron-H configuration and tokenizer assets |
| `Speech/nemo/collections/speechlm2/models/` | Compatible NeMo source tree containing `duplex_stt_model.py` |
| `data/AgentChat/` | Audio files and `audio_manifest.jsonl` |

Write one JSON object per line. Use a unique ID, a path relative to the repository root and the actual duration in seconds.

```json
{"id":"turn-001","category":"dialogue","audio_path":"data/AgentChat/turn-001.wav","duration_seconds":3.2}
```

Once those files are available, run one item.

```bash
python inference_voicechat/run_audio_inference.py --manifest data/AgentChat/audio_manifest.jsonl --output outputs/predictions.jsonl --device cuda:0 --limit 1
```

Read `prediction` and `finish_reason` from the output. Subsequent runs skip IDs that already appear there. Use a fresh output path after changing models or prompts.

</details>

<details>
<summary><strong>Inspect the two-node training plan on CPU</strong></summary>

Set `PYTHONPATH` to `DuplexMinds/src` with `export PYTHONPATH=DuplexMinds/src` on Unix or `$env:PYTHONPATH = "DuplexMinds/src"` in PowerShell.

```bash
python -m opcr_full.cli --config examples/plan.yaml plan
```

The [sample plan](examples/plan.yaml) assigns 8 GPUs to training, 5 to policy sampling, 2 to judging and 1 to a frozen reference model. The planner only checks configuration constraints. It prints `"training_launched": false`.

Training requires a complete experiment configuration, [turn-level data](DuplexMinds/src/opcr_full/data/loader.py), audio, checkpoints, a local judge, `DPO/prompt_v2.py` and three templates under `DuplexMinds/src/opcr_full/judging/prompt_templates/` named `backbrain.md`, `handoff.md` and `grounding.md`. The [launcher](DuplexMinds/src/opcr_full/runtime/cluster.py) targets Alibaba Cloud PAI-DLC using shared storage and an authenticated CLI. The example plan cannot launch a training job.

</details>

## Contributing and license

Please include the command, Python version and a minimal reproduction when [reporting an issue](https://github.com/yijun0268-source/duplexMinds/issues). Remove credentials and private recordings from logs before posting.

The original source code is available under the [MIT License](LICENSE). The demo video and GIF are excluded. Third-party models, datasets and dependencies retain their own licenses.
