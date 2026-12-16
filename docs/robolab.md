# RoboLab-120 evaluation

The evaluation client uses RoboLab's DROID joint-position runner. Install the simulator in its own environment, separate from the policy server.

<details>
<summary>View the RoboLab-120 RFM leaderboard</summary>

[![TG-WGI-RSI ranks first in the RFM track with a 61.0% success rate](leaderboard.png)](leaderboard.png)

[Open the official leaderboard](https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html)

</details>

## Install the simulator

Use Ubuntu 22.04+, an NVIDIA RTX GPU, Python 3.11, Isaac Sim 5.0, and Isaac Lab 2.2.0. Install Git LFS, `uv`, and `ffmpeg` as described in the [RoboLab installation guide](https://github.com/NVlabs/RoboLab/blob/ad45d4f974725d020f82c2b0d77d78533aeba2b3/README.md#getting-started). The pinned revision runs physics at 120 Hz and applies a new action every eight physics steps (15 Hz).

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/RoboLab.git
cd RoboLab
GIT_LFS_SKIP_SMUDGE=1 git checkout ad45d4f974725d020f82c2b0d77d78533aeba2b3
git lfs pull
uv sync --python 3.11 --extra isaac50
source .venv/bin/activate
uv pip install websockets==17.2
```

## Connect to the policy server

Start the [inference server](../README.md#start-the-inference-server) and wait for `READY`. For a single host, keep the server running and open a second shell for RoboLab.

For two hosts, copy the `tg_wgi_rsi` package to the simulator and forward the inference port over SSH. Run the following from the inference host while the server is running. Keep the SSH session open.

```bash
SIM_HOST=user@sim-host
rsync -a --exclude='__pycache__/' tg_wgi_rsi "$SIM_HOST:~/TG-WGI-RSI/"
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:9082:127.0.0.1:9082 "$SIM_HOST"
```

## Run a single task

From the RoboLab root with its environment activated, set `TG_WGI_RSI_DIR` to the parent directory of `tg_wgi_rsi`. Use the absolute path to this directory for a same-host deployment. If you accept the Isaac Sim EULA, set `OMNI_KIT_ACCEPT_EULA=Y` for the first launch.

```bash
TG_WGI_RSI_DIR="$HOME/TG-WGI-RSI"
export PYTHONPATH="$TG_WGI_RSI_DIR${PYTHONPATH:+:$PYTHONPATH}"

python -u -m tg_wgi_rsi.evaluate \
  --task BananaInBowlTask --num-envs 1 \
  --device cuda:0 --kit_args=--/renderer/multiGpu/enabled=false \
  --output-folder-name TG-WGI-RSI_banana
```

## Run all 120 tasks

Omit `--task` to run every task in [task_seeds.json](../tg_wgi_rsi/task_seeds.json). This example runs 10 episodes per task on one GPU.

```bash
python -u -m tg_wgi_rsi.evaluate \
  --num-envs 10 --num-runs 1 \
  --device cuda:0 --kit_args=--/renderer/multiGpu/enabled=false \
  --output-folder-name TG-WGI-RSI_full
```

Read `output/<output-folder-name>/episode_results.jsonl` under the RoboLab root. Add `--video-mode all` to save native RoboLab videos.
