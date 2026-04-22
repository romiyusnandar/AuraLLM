import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "aura-core"))

from aurallm import AuraLLMConfig, AuraLLMModel, CONFIGS  # noqa: E402


def load_config(args):
    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return AuraLLMConfig(**payload)
    config = CONFIGS[args.preset]
    config.max_seq_len = args.seq_len
    config.vocab_size = args.vocab_size
    return config


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    if device == "cuda":
        torch.cuda.empty_cache()

    data = np.load(args.input_npy).astype(np.int64)
    seq_len = data.shape[1]
    print(f"Loaded data: {data.shape[0]:,} seq | {data.shape[0] * seq_len / 1e6:.2f}M tokens")

    config = load_config(args)
    config.max_seq_len = seq_len
    config.dropout = args.dropout

    model = AuraLLMModel(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M")

    loader = DataLoader(
        TensorDataset(torch.from_numpy(data)),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr_max,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    def get_lr(step):
        if step < warmup:
            return args.lr_max * step / warmup
        progress = (step - warmup) / max(1, (total_steps - warmup))
        return args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (1 + math.cos(math.pi * progress))

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()
    best_loss = float("inf")
    model.train()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        count = 0
        optimizer.zero_grad(set_to_none=True)

        for i, (batch,) in enumerate(loader):
            batch = batch.to(device, non_blocking=True)
            x = batch[:, :-1]
            y = batch[:, 1:]

            if device == "cuda":
                with torch.amp.autocast("cuda"):
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                scaler.scale(loss).backward()
            else:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
                loss.backward()

            epoch_loss += loss.item() * args.grad_accum
            count += 1

            if (i + 1) % args.grad_accum != 0:
                continue

            lr = get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if device == "cuda":
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            if device == "cuda":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                elapsed = time.time() - t0
                avg_loss = epoch_loss / max(1, count)
                sps = step / max(1e-8, elapsed)
                eta = (total_steps - step) / max(1e-8, sps)
                print(
                    f"ep={epoch+1} step={step}/{total_steps} loss={avg_loss:.4f} "
                    f"lr={lr:.2e} speed={sps:.2f} step/s eta={eta/60:.1f}m"
                )

            if step % args.save_every == 0:
                ckpt = ckpt_dir / f"pretrain_step_{step}.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config.__dict__,
                        "best_loss": best_loss,
                    },
                    ckpt,
                )
                print(f"Saved checkpoint: {ckpt}")

        avg_epoch_loss = epoch_loss / max(1, count)
        print(f"Epoch {epoch+1} done | loss={avg_epoch_loss:.4f}")
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_path = ckpt_dir / "pretrain_best.pt"
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config.__dict__,
                    "best_loss": best_loss,
                },
                best_path,
            )
            print(f"Updated best model: {best_path} | loss={best_loss:.4f}")

    total_time = time.time() - t0
    print(f"Training done in {total_time/60:.1f} minutes | best_loss={best_loss:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-training engine for AuraLLM.")
    parser.add_argument("--input-npy", default="artifacts/tokens/aura_tokens_256.npy")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints")
    parser.add_argument("--config-json", default="")
    parser.add_argument("--preset", default="micro", choices=list(CONFIGS.keys()))
    parser.add_argument("--vocab-size", type=int, default=32773)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr-max", type=float, default=6e-4)
    parser.add_argument("--lr-min", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=2000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
