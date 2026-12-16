"""Evaluate TG-WGI-RSI with RoboLab's native DROID joint-position runner."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2  # noqa: F401 -- must precede Isaac Lab
import numpy as np
from isaaclab.app import AppLauncher
from robolab.eval.base_client import InferenceClient
from robolab.eval.runner import add_common_eval_args, run_evaluation
from websockets.sync.client import connect

from .contract import (
    ACTION_DIM,
    HORIZON,
    PACKAGE_DIR,
    POLICY_NAME,
    PORT,
    absolute_joint_targets,
    load_statistics,
    model_image,
    normalize_state,
    policy_metadata,
)
from .protocol import pack, unpack

SENSORS = ("over_shoulder_left_camera", "wrist_cam")


class EvaluationClient:
    def __init__(self, websocket):
        self.websocket = websocket
        statistics, digest = load_statistics()
        self.state_stats = statistics["state"]
        metadata = unpack(websocket.recv(timeout=20))
        for key, expected in policy_metadata(digest).items():
            if metadata.get(key) != expected:
                raise ValueError(f"Server {key}: expected {expected!r}, got {metadata.get(key)!r}")
        self.seed_base = 0
        self.begin_episode(0)

    def begin_episode(self, episode):
        self.reset()
        self.next_seed = self.seed_base + episode * 100_000

    def reset(self):
        self.chunks = {}

    def infer_batch(self, obs, instruction, *, env_ids):
        refresh = [env_id for env_id in env_ids if not self.chunks.get(env_id)]
        if refresh:
            proprio = obs["proprio_obs"]
            images = obs["image_obs"]
            anchors, examples = [], []
            for env_id in refresh:
                joints = InferenceClient._to_numpy(proprio["arm_joint_pos"], env_id).astype(np.float32).reshape(7)
                gripper = InferenceClient._to_numpy(proprio["gripper_pos"], env_id).reshape(1)
                state = normalize_state(np.concatenate([joints, gripper]), self.state_stats)
                views = [model_image(InferenceClient._to_numpy(images[sensor], env_id)) for sensor in SENSORS]
                anchors.append(joints)
                examples.append(dict(image=views, state=state, lang=instruction))

            self.websocket.send(pack({"examples": examples, "inference_seed": self.next_seed}))
            response = unpack(self.websocket.recv(timeout=300))
            if not response.get("ok"):
                raise RuntimeError(f"Policy server error: {response['error']}")
            actions = np.asarray(response["data"]["actions"])
            if actions.shape != (len(refresh), HORIZON, ACTION_DIM):
                raise ValueError(f"Unexpected policy action shape {actions.shape}")
            self.chunks.update(
                {
                    env_id: deque(absolute_joint_targets(chunk, anchor))
                    for env_id, chunk, anchor in zip(refresh, actions, anchors, strict=True)
                }
            )
            self.next_seed += 1
        return {env_id: {"action": self.chunks[env_id].popleft(), "viz": None} for env_id in env_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=f"ws://127.0.0.1:{PORT}")
    add_common_eval_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(task_dirs=["benchmark"], num_envs=10, headless=True, video_mode="none")
    args = parser.parse_args()

    seeds = json.loads((PACKAGE_DIR / "task_seeds.json").read_text())
    args.task = args.task or list(seeds)
    if missing := sorted(set(args.task) - seeds.keys()):
        parser.error(f"Unknown RoboLab-120 tasks: {', '.join(missing)}")
    args.enable_cameras = True
    launcher = AppLauncher(args)

    try:
        from isaaclab.sim import SimulationContext
        from robolab.constants import get_output_dir
        from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
        from robolab.robots.droid import WristCameraCfg
        from robolab.variations.camera import OverShoulderLeftCameraCfg

        # The pinned RoboLab registration uses 120 Hz physics and decimation 8.
        auto_register_droid_envs(
            task_dirs=args.task_dirs, task=args.task, cameras=[OverShoulderLeftCameraCfg, WristCameraCfg]
        )
        with connect(args.uri, compression=None, max_size=None, proxy=None, open_timeout=20, ping_interval=None) as ws:
            client = EvaluationClient(ws)

            def make_client(_args):
                client.seed_base = seeds[Path(get_output_dir()).name]
                sim = SimulationContext.instance()
                for _ in range(20):
                    sim.render()
                return client

            run_evaluation(args, policy=POLICY_NAME, client_factory=make_client)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
