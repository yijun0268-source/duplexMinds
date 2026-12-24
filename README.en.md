<h1 align="center">DuplexMinds</h1>

<p align="center"><strong>When should a full-duplex voice agent keep talking, yield the floor, or delegate a task?</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4">Download 4K</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#inference-and-training">Inference and training</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml"><img src="https://github.com/yijun0268-source/duplexMinds/actions/workflows/cpu.yml/badge.svg" alt="CPU checks"></a>
</p>

When someone says “yeah” in the middle of a recipe, the speaker can keep going. When they say “actually, I’m out of eggs,” the speaker needs to stop and adapt. DuplexMinds studies how a voice agent can tell the difference and decide when to ask another model for help.

<p align="center">
  <a href="https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4">
    <img src="docs/media/blue-hour.gif" width="920" alt="A spoken request becomes a Blue Hour jazz concert page with a ticket button">
  </a>
  <br>
  <sub>03:48 · From a spoken request to the Blue Hour concert page</sub>
</p>

## Demo

**04:47** &nbsp; [Download 720p · 19 MB](https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4) &nbsp;·&nbsp; [Download 4K · 98 MB](https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4) &nbsp;·&nbsp; [Recording notes and checksum](docs/media/README.md)

| Time | Scene | What to watch for |
| --- | --- | --- |
| 00:00 | Questions about Paris | Follow a direct answer about the capital and a delegated weather request. |
| 00:33 | A change of ingredients | The agent continues through a backchannel, then stops and revises the recipe. |
| 01:14 | Turn-taking comparison | Kimi-Audio-7B-Instruct and DuplexMinds hear the same mid-sentence correction about summer months. |
| 02:29 | Timing and budgets | Work backward from a train departure and split a lunch bill again when a fourth person joins. |
| 03:40 | Blue Hour | Create a concert landing page and export a PDF poster. |
| 04:09 | Sales and scheduling | Compare ticket sales and move a rehearsal by one hour. |

The edited replay combines synthesized user speech and recorded model replies. Waits were shortened. The computer tasks ran in a local demo workspace without purchases or changes to external calendars.

## How it works

The **Frontbrain** handles speech and conversational timing. It can answer immediately or ask the **Backbrain** for help through a separate function channel. During training, OPCR estimates how well the current policy can solve a task on its own by disabling delegation for a set of probes.

| Question | Implementation |
| --- | --- |
| Did the agent respond appropriately to an interruption? | [Interaction scoring](code/OPCR-FULL/src/opcr_full/rewards/interaction.py) checks stop and continuation events in 80 ms text frames. |
| Was delegation worth the cost? | The [collector](code/OPCR-FULL/src/opcr_full/rollout/collector.py) samples probes and candidates under the same policy. The [scorer](code/OPCR-FULL/src/opcr_full/rollout/scoring.py) compares outcomes. |
| How does feedback update the model? | [Group advantages](code/OPCR-FULL/src/opcr_full/rewards/advantages.py) prioritize task outcomes. The [FSDP trainer](code/OPCR-FULL/src/opcr_full/training/trainer.py) updates the full front model. |
| How do I get text replies from audio files? | [VoiceChat inference](inference_voicechat/run_audio_inference.py) reads an audio manifest and writes predictions to JSONL. |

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

The [example](examples/score_turn.py) holds four synthetic candidate verdicts fixed and changes only the number of successful independent probes.

| Probes passed | Correct direct answer | Correct answer after a useful handoff | Higher reward |
| :---: | ---: | ---: | --- |
| 1 / 4 | 1.000 | 1.275 | Useful handoff |
| 4 / 4 | 1.000 | 0.900 | Direct answer |

In the [verified handoff reward](code/OPCR-FULL/src/opcr_full/rewards/world.py), a useful handoff earns a one-time bonus of `0.5 × (1 − probe success rate)` in this example. Each call costs `0.1`. These numbers illustrate the scoring rule. They do not measure model accuracy.

## Inference and training

The CPU dependencies in `requirements.txt` cover the example, tests and resource planner. Full inference and training require additional local assets. This release excludes model weights, training data, some prompt templates, the speech synthesis service and the desktop application shown in the video.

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

Set `PYTHONPATH` to `code/OPCR-FULL/src` with `export PYTHONPATH=code/OPCR-FULL/src` on Unix or `$env:PYTHONPATH = "code/OPCR-FULL/src"` in PowerShell.

```bash
python -m opcr_full.cli --config examples/plan.yaml plan
```

The [sample plan](examples/plan.yaml) assigns 8 GPUs to training, 5 to policy sampling, 2 to judging and 1 to a frozen reference model. The planner only checks configuration constraints. It prints `"training_launched": false`.

Training requires a complete experiment configuration, [turn-level data](code/OPCR-FULL/src/opcr_full/data/loader.py), audio, checkpoints, a local judge, `DPO/prompt_v2.py` and three templates under `code/OPCR-FULL/src/opcr_full/judging/prompt_templates/` named `backbrain.md`, `handoff.md` and `grounding.md`. The [launcher](code/OPCR-FULL/src/opcr_full/runtime/cluster.py) targets Alibaba Cloud PAI-DLC using shared storage and an authenticated CLI. The example plan cannot launch a training job.

</details>

## Contributing and license

Please include the command, Python version and a minimal reproduction when [reporting an issue](https://github.com/yijun0268-source/duplexMinds/issues). Remove credentials and private recordings from logs before posting.

The original source code is available under the [MIT License](LICENSE). The demo video and GIF are excluded. Third-party models, datasets and dependencies retain their own licenses.
