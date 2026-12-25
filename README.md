<h1 align="center">DuplexMinds</h1>

<p align="center"><a href="README.zh-CN.md">Chinese version</a></p>

Full-duplex speech models can already handle everyday questions and interactions. As user requests grow more complex, a voice agent’s own **knowledge, reasoning and tool-use capabilities** are often insufficient for real-world tasks.

**Front–back brain collaboration** offers a way to address this problem. The full-duplex voice agent acts as the front brain. It delegates a user task to a more capable back brain and continues working with the returned result.

## Demo

https://github.com/user-attachments/assets/f571a1a3-5d7c-421e-9412-0f49e3118f95

[Download 720p](https://github.com/yijun0268-source/duplexMinds/raw/refs/heads/main/docs/media/duplexminds.mp4) · [Download 4K](https://github.com/yijun0268-source/duplexMinds/releases/download/demo-v1/DuplexMinds-4K.mp4)

## Delegation and independent replies

A complex voice request may involve identifying intent, retrieving facts, reasoning through multiple steps and calling a tool. The front brain can delegate a task asynchronously and receive the result from the back brain.

**Over-delegation** increases latency and compute cost. **Answering too often without help** reduces the task completion rate.

A promising approach is to let the front brain recognize the limits of its own capabilities and decide when to call the back brain. As the front brain improves during training, conventional SFT and RL methods struggle to balance its changing capabilities with the timing of delegation.

## Training methods

In NVIDIA’s front–back brain architecture, tasks that need delegation are labeled in advance. **Supervised fine-tuning (SFT)** teaches the front brain when to ask for help. Early in training, it needs help. Later, it can solve the same task alone but still delegates because the labels stay fixed.

Traditional **Group Relative Policy Optimization (GRPO)** supports online training. When final answer correctness is the only reward, a correct independent answer and a correct answer with back-end help both earn 1 point. The reward ignores whether delegation was necessary.

**Teacher–Student Curriculum Learning (TSCL)** adjusts the task mix based on learning progress. **SENTINEL** creates new tasks from task performance and failure traces to address capability gaps.

**How should training data adapt as the front brain’s capabilities change?**

| Training method | Online training | Over- and under-delegation | Adjusts delegation reward to current ability | Adjusts training data using past results |
| --- | :---: | :---: | :---: | :---: |
| DPO (fixed preference pairs) | ✗ | ✓ | ✗ | ✗ |
| SFT (fixed demonstrations) | ✗ | ✗ | ✗ | ✗ |
| Traditional GRPO (correctness only) | ✓ | ✗ | ✗ | ✗ |
| DelegateRL | ✓ | ✓ | ✓ | ✗ |
| **DuplexMinds (full method)** | ✓ | ✓ | ✓ | ✓ |

We propose **dynamically calibrating the delegation reward** to the front brain’s current ability and **adapting training data** based on past optimization results.

## DelegateRL

**Capability-Calibrated Reinforcement Learning for Task Delegation**

Early in training, the front end needs help and delegation is favored. Later, it can answer the same question on its own and a local reply is favored. DelegateRL dynamically adjusts the delegation reward based on the front end’s current ability to solve the task on its own.

### Assess the front end’s current ability

Before each front-end rollout, use the same question and the same weights. Disable calls to the back end. Judge $K$ independent attempts to estimate the front end’s local success rate.

$$
\hat{p}_t(x)=\frac{1}{K}\sum_{k=1}^{K}S_k^{\mathrm{probe}}
$$

### During the front-end rollout

Back-end calls are optional. The question and weights stay fixed. Only back-end access changes. The front end can reply locally or delegate.

- $S_i=1$ if the answer is correct, 0 otherwise.
- $N_i$ counts calls. If $N_i>0$ then $d_i=1$, otherwise 0.

### Calibrate the delegation reward

$$
R_i = S_i + \alpha d_i \bigl(S_i - \hat{p}_t(x)\bigr) - \lambda N_i
$$

The reward combines the task score, weighted gain and call cost. For a delegated reply, add $\alpha$ times the difference between the task score and the local success rate. Then subtract $\lambda$ for each back-end call.

**How much does one call add if both replies are correct?**

$$
\Delta R = \alpha\bigl(1-\hat{p}_t(x)\bigr)-\lambda
$$

As local success rises, delegation earns less. The front end learns when to act on its own and when to ask the back end for help.

## Multi-scenario speech dataset

We constructed a multi-scenario speech dataset to improve coverage of diverse and long-tail tasks, supporting front–back brain collaboration and adaptive model training.

| Speech data category | Source sessions | Assistant turns | User speech (h) |
| --- | ---: | ---: | ---: |
| World knowledge | 24,227 | 24,227 | 52.65 |
| Native tools | 14,805 | 23,167 | 55.74 |
| Front–back dialogue | 10,000 | 29,900 | 68.47 |
| **Total** | **49,032** | **77,294** | **176.86** |

Low-frequency tasks may still receive insufficient training, motivating adaptive data selection and generation.

## Adaptive data selection and generation

Model performance guides the choice of training data. **Every 10 checkpoints**, past and current results guide the next round.

1. **Qwen4 compares traces** from successful and failed attempts.
2. **Adjust the training data** by adding or resampling tasks for weak skills.
3. **Retrain the front end** using DelegateRL with OPCR and GRPO.
4. **Check progress on new tasks** using success rate and back-end calls.

### How does the system locate an error?

**3 mugs** at &#36;5 each, plus &#36;3 shipping per order. Total **&#36;18**.

| Level | What does each level check? | What do the recorded traces show? |
| --- | --- | --- |
| Primitive information | Did the model extract the correct inputs? Check the items, values, attributes, operators and conditions against the original task and tool inputs. | Quantity = 3, price = &#36;5, fee = &#36;3. All three tool inputs are correct. |
| Relational structure | Did the model apply the rule correctly? Check how values map to items, how operations depend on each other and where each rule applies. | Local A charges &#36;9 for shipping. Replay charges &#36;3. Local A charged shipping three times instead of once. |
| Reasoning and collaborative decision-making | Was the reasoning correct, and was delegation necessary? Check what the front end can solve alone, when it asks for help, what it sends and how it uses the reply. | Compare Local A, Local B and the delegated route. |

| Route | Request | Result | Final | Calls |
| --- | --- | ---: | ---: | ---: |
| Local A | 3 × (&#36;5 + &#36;3) | &#36;24 | &#36;24 ✗ | 0 |
| Local B | 3 × &#36;5 + &#36;3 | &#36;18 | &#36;18 ✓ | 0 |
| Delegated | Add &#36;3 once to &#36;15. | &#36;18 | &#36;18 ✓ | 1 |

Model errors guide data selection, enabling training data and model capabilities to improve together.

## Real-time interaction

Does introducing a front–back brain architecture to improve complex reasoning affect the model’s existing real-time interaction ability?

| Agent | Reply rate after an interruption ↑ | Average reply delay (ms) ↓ | Cuts in during pauses ↓ | Cuts in while the user is speaking ↓ |
| --- | ---: | ---: | ---: | ---: |
| Moshi (2024) | 34.50% | 227.2 | 15.33% | 12.73% |
| BayLing-Duplex (2026) | 81.50% | 2670.9 | 6.57% | 29.09% |
| Haru-4B (2026) | 26.00% | 3584.6 | 2.19% | 14.55% |
| Lychee-FD (2026) | 92.50% | 661.6 | 30.66% | 14.55% |
| PersonaPlex (2026) | 89.50% | 225.3 | 39.42% | 14.55% |
| VoiceChat (2026) | 98.50% | 516.5 | 10.22% | 3.64% |
| **DuplexMinds (Ours)** | **99.50%** | **434.2** | **11.68%** | **5.45%** |

↑ Higher is better. ↓ Lower is better.

DuplexMinds ranked **first among seven agents** with a **99.50%** reply rate after an interruption. Average reply delay decreased from 516.5 ms for the VoiceChat base model to **434.2 ms**, a reduction of **about 16%**.

The front brain retained strong real-time interaction capabilities after the introduction of front–back brain collaborative training.
