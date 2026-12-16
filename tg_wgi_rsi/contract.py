"""Checkpoint I/O shared by the policy and the RoboLab client."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE_DIR = Path(__file__).resolve().parent
POLICY_NAME = "TG-WGI-RSI"
HORIZON = 16
ACTION_DIM = 8
FLOW_STEPS = 4
CAMERAS = ("exterior_1_left", "wrist_left")
CONTROL_HZ = 15
PORT = 9082
STATS_PATH = PACKAGE_DIR / "dataset_statistics.json"


def load_statistics():
    raw = STATS_PATH.read_bytes()
    return json.loads(raw)["oxe_droid"], hashlib.sha256(raw).hexdigest()


def policy_metadata(stats_hash):
    return {
        "policy": POLICY_NAME,
        "camera_order": list(CAMERAS),
        "state_normalization": "min_max",
        "state_dim": ACTION_DIM,
        "action_chunk_size": HORIZON,
        "action_mode": "rel",
        "gripper_action_semantics": "closed_fraction",
        "execution_control_hz": CONTROL_HZ,
        "num_inference_timesteps": FLOW_STEPS,
        "norm_stats_sha256": stats_hash,
    }


def model_image(rgb):
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
    if image.size not in {(320, 180), (224, 224)}:
        image = image.resize((320, 180))
    return np.asarray(image.resize((224, 224)))


def normalize_state(state, statistics):
    state = np.asarray(state, dtype=np.float32).reshape(ACTION_DIM)
    if not np.isfinite(state).all():
        raise ValueError("Proprioceptive state must be finite")
    low = np.asarray(statistics["min"], dtype=np.float32)
    high = np.asarray(statistics["max"], dtype=np.float32)
    varying = high != low
    result = np.zeros_like(state)
    result[varying] = 2 * (state[varying] - low[varying]) / (high[varying] - low[varying]) - 1
    return result[None, :]


def absolute_joint_targets(relative_actions, observed_joints):
    targets = np.asarray(relative_actions, dtype=np.float32).copy()
    if targets.shape != (HORIZON, ACTION_DIM) or not np.isfinite(targets).all():
        raise ValueError(f"Expected a finite ({HORIZON}, {ACTION_DIM}) action chunk, got {targets.shape}")
    targets[:, :7] += observed_joints
    targets[:, 7] = targets[:, 7] > 0.5
    return targets
