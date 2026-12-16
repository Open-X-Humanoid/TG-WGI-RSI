"""Start the TG-WGI-RSI policy server or run a local checkpoint smoke test."""

import argparse
import asyncio
import logging
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve

from .contract import ACTION_DIM, PORT
from .model import DEFAULT_CHECKPOINT, Policy
from .protocol import pack, unpack


async def run_server(policy, port):
    async def handle(connection):
        await connection.send(pack(policy.metadata))
        async for payload in connection:
            try:
                request = unpack(payload)
                actions = policy.predict_action(request["examples"], request["inference_seed"])
                response = {"ok": True, "data": {"actions": actions}}
            except Exception as error:
                logging.exception("Policy request failed")
                response = {"ok": False, "error": {"message": str(error)}}
            await connection.send(pack(response))

    async with serve(
        handle, "127.0.0.1", port, compression=None, max_size=64 * 1024 * 1024, ping_interval=None
    ) as server:
        logging.info("READY %s", policy.metadata)
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Path to the .pt file (default: %(default)s)."
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--check", action="store_true", help="Run one local forward pass and exit.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. Supply the original pytorch_model.pt with --checkpoint.")

    logging.basicConfig(level=logging.INFO)
    policy = Policy(args.checkpoint, args.device)
    if args.check:
        frame = np.full((224, 224, 3), 128, dtype=np.uint8)
        example = {
            "image": [frame, frame],
            "state": np.zeros((1, ACTION_DIM), dtype=np.float32),
            "lang": "Pick up the banana and place it in the bowl",
        }
        actions = policy.predict_action([example], 1_000_000_000)
        print(f"{policy.metadata['policy']} produced {actions.shape} {actions.dtype} actions")
        return

    asyncio.run(run_server(policy, args.port))


if __name__ == "__main__":
    main()
