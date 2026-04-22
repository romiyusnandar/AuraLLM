import numpy as np
import time
import math
import torch
from torch.utils.data import TensorDataset, DataLoader
import sys

sys.path.insert(0, "/content/auraLLM")
from aurallm.model import AuraLLMModel
from aurallm.config import AuraLLMConfig

# =========================================================
# SETUP
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
if device == "cuda":
    torch.cuda.empty_cache()

# =========================================================
# LOAD TOKEN DATA
# =========================================================
data = np.load("/content/auraLLM/aura_tokens_256.npy").astype(np.int64)
print(f"âœ… Data: {data.shape[0]:,} seqs | {data.shape[0] * data.shape[1] / 1e6:.2f}M tokens")

seq_len = data.shape[1]

# =========================================================
# MODEL CONFIG
# =========================================================
config = AuraLLMConfig(
    vocab_size=32773,
    n_layers=6,
    n_heads=6,
    n_embd=384,
    n_inner=1536,
    max_seq_len=seq_len,
    dropout=0.05
)

model = AuraLLMModel(config).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"ðŸ”¥ Model: {n_params/1e6:.2f}M params")

if device == "cuda":
    print(f"VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# =========================================================
# HYPERPARAMS
# =========================================================
BATCH_SIZE = 32
GRAD_ACCUM = 4
EPOCHS = 3
LR_MAX = 6e-4
LR_MIN = 6e-5
WEIGHT_DECAY = 0.1
CHECKPOINT_DIR = "/content/auraLLM"

loader = DataLoader(
    TensorDataset(torch.from_numpy(data)),
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    num_workers=2,
    persistent_workers=True,
    drop_last=True
)

STEPS_PER_EPOCH = len(loader) // GRAD_ACCUM
TOTAL_STEPS = STEPS_PER_EPOCH * EPOCHS
WARMUP = max(1, int(TOTAL_STEPS * 0.05))

print(f"ðŸ“‹ {EPOCHS} epochs | {TOTAL_STEPS:,} steps | eff_batch={BATCH_SIZE * GRAD_ACCUM}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR_MAX,
    betas=(0.9, 0.95),
    weight_decay=WEIGHT_DECAY
)

def get_lr(step):
    if step < WARMUP:
        return LR_MAX * step / WARMUP
    progress = (step - WARMUP) / max(1, (TOTAL_STEPS - WARMUP))
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * progress))

scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

# =========================================================
# TRAIN LOOP
# =========================================================
step = 0
t0 = time.time()
best_loss = float("inf")

model.train()
print("\nðŸš€ PRE-TRAINING DIMULAI!")
print("=" * 60)

for epoch in range(EPOCHS):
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
                loss = loss / GRAD_ACCUM
            scaler.scale(loss).backward()
        else:
            _, loss = model(x, y)
            loss = loss / GRAD_ACCUM
            loss.backward()

        epoch_loss += loss.item() * GRAD_ACCUM
        count += 1

        if (i + 1) % GRAD_ACCUM == 0:
            lr = get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if device == "cuda":
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            if device == "cuda":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % 200 == 0:
                elapsed = time.time() - t0
                avg_loss = epoch_loss / count
                steps_per_sec = step / elapsed if elapsed > 0 else 0
                eta_sec = (TOTAL_STEPS - step) / steps_per_sec if steps_per_sec > 0 else 0

                if device == "cuda":
                    vram = torch.cuda.memory_allocated() / 1e9
                    print(
                        f"Ep{epoch+1} | {step}/{TOTAL_STEPS} | "
                        f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                        f"{steps_per_sec:.2f} step/s | ETA: {eta_sec/60:.1f}m | "
                        f"VRAM: {vram:.2f}GB"
                    )
                else:
                    print(
                        f"Ep{epoch+1} | {step}/{TOTAL_STEPS} | "
                        f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                        f"{steps_per_sec:.2f} step/s | ETA: {eta_sec/60:.1f}m"
                    )

            if step % 2000 == 0:
                ckpt_path = f"{CHECKPOINT_DIR}/pretrain_step_{step}.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config.__dict__,
                        "best_loss": best_loss,
                    },
                    ckpt_path
                )
                print(f"ðŸ’¾ Checkpoint saved: {ckpt_path}")

    avg_epoch_loss = epoch_loss / count
    print(f"\nâœ… Epoch {epoch+1} selesai | Loss: {avg_epoch_loss:.4f} | {(time.time()-t0)/60:.1f}m")

    if avg_epoch_loss < best_loss:
        best_loss = avg_epoch_loss
        best_path = f"{CHECKPOINT_DIR}/pretrain_best.pt"
        torch.save(
            {
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config.__dict__,
                "best_loss": best_loss,
            },
            best_path
        )
        print(f"ðŸ† Best model saved! Loss: {best_loss:.4f}")

total_time = time.time() - t0
print("\n" + "=" * 60)
print("ðŸŽ‰ PRE-TRAINING SELESAI!")
print(f"Best Loss: {best_loss:.4f}")
print(f"Waktu total: {total_time/60:.1f} menit")

