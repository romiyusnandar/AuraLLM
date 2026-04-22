import argparse
import os
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast


def flush_buffer_to_memmap(buffer, arr, row_idx, seq_len):
    n_full_tokens = (len(buffer) // seq_len) * seq_len
    if n_full_tokens == 0:
        return buffer, row_idx

    usable = buffer[:n_full_tokens]
    remain = buffer[n_full_tokens:]

    chunk = np.array(usable, dtype=np.int32).reshape(-1, seq_len)
    n_rows = chunk.shape[0]
    end_idx = row_idx + n_rows

    if end_idx > arr.shape[0]:
        raise RuntimeError(
            f"Memmap penuh. Naikkan max_rows_estimate. Butuh row > {arr.shape[0]:,}"
        )

    arr[row_idx:end_idx] = chunk
    return remain, end_idx


def run(args):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer_dir)
    tokenizer.model_max_length = 10_000_000
    ds = load_dataset(args.dataset_name, split=args.split)

    output_path = Path(args.output_npy)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(output_path) + ".tmp"
    arr = np.memmap(
        tmp_path,
        dtype=np.int32,
        mode="w+",
        shape=(args.max_rows_estimate, args.seq_len),
    )

    buffer = []
    row_idx = 0
    total_tokens = 0

    for i, text in enumerate(ds[args.text_column]):
        if not isinstance(text, str) or not text.strip():
            continue

        ids = tokenizer.encode(text, add_special_tokens=not args.no_special_tokens)
        buffer.extend(ids)
        total_tokens += len(ids)

        if len(buffer) >= args.seq_len * 10000:
            buffer, row_idx = flush_buffer_to_memmap(buffer, arr, row_idx, args.seq_len)
            arr.flush()

        if (i + 1) % 10000 == 0:
            print(
                f"Processed {i+1:,} rows | total tokens: {total_tokens:,} "
                f"| saved rows: {row_idx:,} | buffer: {len(buffer):,}"
            )

    buffer, row_idx = flush_buffer_to_memmap(buffer, arr, row_idx, args.seq_len)
    arr.flush()

    final_arr = np.memmap(
        tmp_path,
        dtype=np.int32,
        mode="r",
        shape=(args.max_rows_estimate, args.seq_len),
    )
    final_compact = np.array(final_arr[:row_idx])
    np.save(str(output_path), final_compact)

    del arr
    del final_arr
    os.remove(tmp_path)
    print(f"Saved token file: {output_path} | shape=({row_idx}, {args.seq_len})")


def parse_args():
    parser = argparse.ArgumentParser(description="Pretokenize dataset into fixed-length npy chunks.")
    parser.add_argument("--dataset-name", default="AuraLLM/aura-pretrain-id")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--tokenizer-dir", default="aura-train/aura_tokenizer_v2")
    parser.add_argument("--output-npy", default="artifacts/tokens/aura_tokens_256.npy")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-rows-estimate", type=int, default=2_000_000)
    parser.add_argument("--no-special-tokens", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

