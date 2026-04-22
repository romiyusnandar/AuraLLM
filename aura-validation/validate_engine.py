import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "aura-core"))

from aurallm import AuraLLMConfig, AuraLLMModel  # noqa: E402


@torch.no_grad()
def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    config = AuraLLMConfig(**ckpt["config"])
    model = AuraLLMModel(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = np.load(args.input_npy).astype(np.int64)
    if args.max_batches > 0:
        max_rows = min(data.shape[0], args.max_batches * args.batch_size)
        data = data[:max_rows]

    n_rows = data.shape[0] - (data.shape[0] % args.batch_size)
    data = data[:n_rows]
    tensor = torch.from_numpy(data)

    losses = []
    for i in range(0, n_rows, args.batch_size):
        batch = tensor[i : i + args.batch_size].to(device)
        x = batch[:, :-1]
        y = batch[:, 1:]
        _, loss = model(x, y)
        losses.append(loss.item())

    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(mean_loss)
    print(f"Validation loss: {mean_loss:.4f}")
    print(f"Validation perplexity: {ppl:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Simple validation runner for AuraLLM checkpoints.")
    parser.add_argument("--checkpoint-path", default="artifacts/checkpoints/pretrain_best.pt")
    parser.add_argument("--input-npy", default="artifacts/tokens/aura_tokens_256.npy")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
