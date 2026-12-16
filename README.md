<p align="center">
  <a href="https://www.x-humanoid.com/">
    <img src="docs/logo.png" width="183" alt="北京人形 · X-Humanoid">
  </a>
</p>

<h1 align="center">TG-WGI-RSI</h1>

<p align="center">
  <strong>RoboLab-120 · #1 in the Robot Foundation Models (RFM) track</strong><br>
  61.0% success rate · 120 tasks · 3,000 episodes
</p>

<p align="center">
  <strong>Main Contributors</strong><br>
  <strong>Ensong&nbsp;Liu</strong> ·
  <strong>Qiyuan&nbsp;Zhuang</strong> ·
  <strong>Ning&nbsp;Liu</strong><sup>†</sup> ·
  <strong>Zhengping&nbsp;Che</strong><sup>†</sup><br>
  X-Humanoid · Beijing Humanoid Robot Innovation Center<br>
  <sub>† Project leads</sub>
</p>

<p align="center">
  <a href="https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html">NVIDIA RoboLab Leaderboard</a> ·
  <a href="#checkpoint">Checkpoint</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#python-inference">Python Inference</a> ·
  <a href="docs/robolab.md">Evaluation Guide</a>
</p>

**TG-WGI-RSI** is a vision-language-action model built on the robotics RSI framework. This repository provides the inference code and evaluation client for X-Humanoid's [RoboLab-120](https://research.nvidia.com/labs/srl/projects/robolab/) submission.

## RoboLab-120 results

On the [official RoboLab-120 leaderboard](https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html), TG-WGI-RSI scored **75.1** with **1,830 successes in 3,000 episodes** (25 per task). Select **RFMs** and **Default** instructions to view the ranking.

<p align="center">
  <a href="docs/leaderboard.png">
    <img src="docs/leaderboard.png" width="100%" alt="RoboLab-120 RFM leaderboard showing TG-WGI-RSI in first place with a 61.0% success rate and a score of 75.1">
  </a>
</p>

## Quick start

### Install dependencies

Run these commands from the repository root on Linux with Python 3.10. GPU inference requires native BF16 support and a CUDA 12.4-compatible driver.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### Checkpoint

**TG-WGI-RSI** · Download link pending
<!-- Replace "Download link pending" with [Download checkpoint](CHECKPOINT_URL). -->

Save the weights as `checkpoints/pytorch_model.pt`.

### Start the inference server

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m tg_wgi_rsi.serve
```

### Run RoboLab evaluation

When the server prints `READY`, it accepts connections at `ws://127.0.0.1:9082`. Keep it running and follow the [simulator setup](docs/robolab.md#install-the-simulator) to [run one task](docs/robolab.md#run-a-single-task) or [evaluate all 120 tasks](docs/robolab.md#run-all-120-tasks).

## Python inference

To run inference without a server, load the checkpoint with `Policy`. Replace the sample images and robot state below with observations from the same time step.

```python
import numpy as np

from tg_wgi_rsi.contract import absolute_joint_targets, load_statistics, model_image, normalize_state
from tg_wgi_rsi.model import DEFAULT_CHECKPOINT, Policy

policy = Policy(DEFAULT_CHECKPOINT, device="cuda")
stats, _ = load_statistics()

shoulder = np.full((180, 320, 3), 128, dtype=np.uint8)
wrist = shoulder.copy()
joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8], dtype=np.float32)
gripper = 0.0
example = {
    "image": [model_image(shoulder), model_image(wrist)],
    "state": normalize_state([*joints, gripper], stats["state"]),
    "lang": "Pick up the banana and place it in the bowl",
}

actions = policy.predict_action([example], inference_seed=42)
targets = absolute_joint_targets(actions[0], joints)
print(targets.shape)  # (16, 8)
```

| Field | Format |
| --- | --- |
| `image` | Left shoulder view followed by wrist view. Each processed image is a `224 × 224 × 3` RGB array of type `uint8`. |
| `state` | Seven joint positions and one gripper position, min-max normalized with the bundled statistics. |
| `lang` | A natural-language instruction for each observation. |
| `inference_seed` | Unsigned 32-bit integer shared by the batch. |
| `actions` | A `float32` array of shape `(batch, 16, 8)`. Each row contains seven joint offsets and a gripper closed fraction. |

Each offset is relative to the joint positions at observation time. `absolute_joint_targets` adds the same observed positions to every row and closes the gripper when the predicted fraction exceeds 0.5. The RoboLab client executes the 16 targets at 15 Hz before requesting another prediction.

## License

The original TG-WGI-RSI code is released under the [MIT License](LICENSE). The [NVIDIA action expert](tg_wgi_rsi/action_model.py) is licensed under the [Apache License 2.0](LICENSE-APACHE).

## Acknowledgements

We thank the [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab) team for the evaluation benchmark and the [Qwen](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) team for the bundled processor and tokenizer.
# TG-WGI-RSI
