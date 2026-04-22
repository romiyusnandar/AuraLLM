import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_step(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Single Colab entrypoint for AuraLLM pretraining.")
    parser.add_argument("--skip-pretokenize", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--run-validation", action="store_true")
    parser.add_argument("--dataset-name", default="AuraLLM/aura-pretrain-id")
    parser.add_argument("--tokenizer-dir", default="aura-train/aura_tokenizer_v2")
    parser.add_argument("--tokens-path", default="artifacts/tokens/aura_tokens_256.npy")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints")
    parser.add_argument("--preset", default="micro")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if not args.skip_pretokenize:
        run_step(
            [
                sys.executable,
                "aura-train/pretokenize_engine.py",
                "--dataset-name",
                args.dataset_name,
                "--tokenizer-dir",
                args.tokenizer_dir,
                "--output-npy",
                args.tokens_path,
                "--seq-len",
                str(args.seq_len),
            ]
        )

    if not args.skip_train:
        run_step(
            [
                sys.executable,
                "aura-train/train_engine.py",
                "--input-npy",
                args.tokens_path,
                "--checkpoint-dir",
                args.checkpoint_dir,
                "--preset",
                args.preset,
                "--seq-len",
                str(args.seq_len),
                "--batch-size",
                str(args.batch_size),
                "--grad-accum",
                str(args.grad_accum),
                "--epochs",
                str(args.epochs),
            ]
        )

    if args.run_validation:
        run_step(
            [
                sys.executable,
                "aura-validation/validate_engine.py",
                "--checkpoint-path",
                str(Path(args.checkpoint_dir) / "pretrain_best.pt"),
                "--input-npy",
                args.tokens_path,
            ]
        )


if __name__ == "__main__":
    main()

