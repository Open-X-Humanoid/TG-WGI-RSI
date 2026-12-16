"""Load the released checkpoint and predict relative-joint action chunks."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLModel

from .action_model import DEPTH, WIDTH, ActionExpert
from .contract import ACTION_DIM, CAMERAS, HORIZON, PACKAGE_DIR, load_statistics, policy_metadata

PROCESSOR_DIR = PACKAGE_DIR / "processor"
DEFAULT_CHECKPOINT = PACKAGE_DIR.parent / "checkpoints" / "pytorch_model.pt"
VLM_PREFIX = "qwen_vl_interface.model."
FAST_VOCAB = range(151669, 153717)
STATE_BINS = np.linspace(-1, 1, 257)[:-1]


class Policy(nn.Module):
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        super().__init__()
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("CUDA inference requires a GPU with native BF16 support")

        self.processor = AutoProcessor.from_pretrained(PROCESSOR_DIR, local_files_only=True)
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "left"
        names = [f"<robot_action_{index}>" for index in range(len(FAST_VOCAB))]
        tokenizer.add_special_tokens({"additional_special_tokens": names}, replace_additional_special_tokens=False)
        if tokenizer.convert_tokens_to_ids(names) != list(FAST_VOCAB):
            raise ValueError("Bundled processor did not reproduce the checkpoint's FAST token IDs")
        self.boundary = [
            *tokenizer.encode("ACTION:", add_special_tokens=False),
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
        ]

        checkpoint_weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        backbone_weights = {
            name.removeprefix(VLM_PREFIX + "model."): tensor
            for name, tensor in checkpoint_weights.items()
            if name.startswith(VLM_PREFIX + "model.")
        }
        # The original Qwen model ties the input embedding and LM head. Strict
        # loading visits the LM head last, so its tensor becomes the shared weight.
        backbone_weights["language_model.embed_tokens.weight"] = checkpoint_weights[VLM_PREFIX + "lm_head.weight"]
        config = Qwen3VLConfig.from_pretrained(PROCESSOR_DIR, local_files_only=True)
        config.text_config.vocab_size = FAST_VOCAB.stop
        self.backbone, info = Qwen3VLModel.from_pretrained(
            None,
            config=config,
            state_dict=backbone_weights,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(info.values()):
            raise RuntimeError(f"Checkpoint vision-language weights do not match the backbone: {info}")
        # Match the benchmark's BF16 conversion, including Qwen's RoPE buffers.
        self.backbone.to(device=device, dtype=torch.bfloat16)

        hidden_size = config.text_config.hidden_size
        with torch.device("meta"):
            self.action_model = ActionExpert()
            self.project_layers = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, WIDTH)) for _ in range(DEPTH)
            )
        expert_weights = {name: tensor for name, tensor in checkpoint_weights.items() if not name.startswith(VLM_PREFIX)}
        nn.ModuleDict({"action_model": self.action_model, "project_layers": self.project_layers}).load_state_dict(
            expert_weights, strict=True, assign=True
        )
        self.action_model.to(device=device, dtype=torch.bfloat16)
        self.project_layers.to(device=device, dtype=torch.bfloat16)

        statistics, digest = load_statistics()
        self.action_low = np.asarray(statistics["action"]["min"], dtype=np.float32)
        self.action_range = np.asarray(statistics["action"]["max"], dtype=np.float32) - self.action_low
        self.metadata = policy_metadata(digest)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.eval()

    def _input_messages(self, examples):
        messages = []
        for example in examples:
            images = [np.asarray(frame) for frame in example["image"]]
            if len(images) != len(CAMERAS) or any(
                frame.shape != (224, 224, 3) or frame.dtype != np.uint8 for frame in images
            ):
                raise ValueError("Expected two ordered uint8 RGB images of size 224 x 224")
            state = np.asarray(example["state"], dtype=np.float32).reshape(ACTION_DIM)
            if not np.isfinite(state).all():
                raise ValueError("Normalized state must be finite")
            tokens = " ".join(map(str, np.digitize(state, STATE_BINS) - 1))
            instruction = f"{example['lang']} [STATE] {tokens} [ACTION]"
            messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            *[{"type": "image", "image": Image.fromarray(frame)} for frame in images],
                            {"type": "text", "text": instruction},
                        ],
                    }
                ]
            )
        return messages

    @torch.inference_mode()
    def predict_action(self, examples, inference_seed):
        if not examples or not isinstance(inference_seed, int) or not 0 <= inference_seed <= 2**32 - 1:
            raise ValueError("Expected a nonempty batch and an unsigned 32-bit inference seed")
        device = self.backbone.device
        inputs = self.processor.apply_chat_template(
            self._input_messages(examples),
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        ids = inputs["input_ids"]
        suffix = ids.new_tensor(self.boundary).expand(ids.shape[0], -1)
        inputs["input_ids"] = torch.cat((ids, suffix), dim=1)
        inputs["attention_mask"] = F.pad(inputs["attention_mask"], (0, len(self.boundary)), value=1)
        mask = inputs["attention_mask"].bool()

        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = self.backbone(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)
            layers = [
                projector(hidden.masked_fill(~mask.unsqueeze(-1), 0))
                for projector, hidden in zip(self.project_layers, output.hidden_states[-DEPTH:], strict=True)
            ]
        del output
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actions = self.action_model(layers, mask, inference_seed).float().cpu().numpy()
        if actions.shape != (len(examples), HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid model action chunk {actions.shape}")
        return (actions + 1) / 2 * self.action_range + self.action_low
