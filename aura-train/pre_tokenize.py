import os
import numpy as np
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

# =========================================================
# CONFIG
# =========================================================
TOKENIZER_DIR = "/content/aura_tokenizer_v2"
DATASET_NAME = "AuraLLM/aura-pretrain-id"
OUTPUT_NPY = "/content/auraLLM/aura_tokens_256.npy"

SEQ_LEN = 256
ADD_SPECIAL_TOKENS = True
MAX_ROWS_ESTIMATE = 2_000_000   # estimasi awal, bisa dibesarkan kalau perlu

# =========================================================
# LOAD TOKENIZER
# =========================================================
tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_DIR)

# Supaya warning model_max_length tidak ganggu saat preprocessing
tokenizer.model_max_length = 10_000_000

print("Vocab size tokenizer:", tokenizer.vocab_size)
print("BOS:", tokenizer.bos_token, tokenizer.bos_token_id)
print("EOS:", tokenizer.eos_token, tokenizer.eos_token_id)
print("UNK:", tokenizer.unk_token, tokenizer.unk_token_id)

# =========================================================
# LOAD DATASET
# =========================================================
ds = load_dataset(DATASET_NAME, split="train")

# =========================================================
# MEMMAP OUTPUT
# =========================================================
os.makedirs(os.path.dirname(OUTPUT_NPY), exist_ok=True)
tmp_path = OUTPUT_NPY + ".tmp"
arr = np.memmap(tmp_path, dtype=np.int32, mode="w+", shape=(MAX_ROWS_ESTIMATE, SEQ_LEN))

buffer = []
row_idx = 0
total_tokens = 0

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
            f"Memmap penuh. Naikkan MAX_ROWS_ESTIMATE. "
            f"Butuh row > {arr.shape[0]:,}"
        )

    arr[row_idx:end_idx] = chunk
    return remain, end_idx

for i, text in enumerate(ds["text"]):
    if not isinstance(text, str) or not text.strip():
        continue

    ids = tokenizer.encode(text, add_special_tokens=ADD_SPECIAL_TOKENS)
    buffer.extend(ids)
    total_tokens += len(ids)

    # flush tiap buffer cukup besar
    if len(buffer) >= SEQ_LEN * 10000:
        buffer, row_idx = flush_buffer_to_memmap(buffer, arr, row_idx, SEQ_LEN)
        arr.flush()

    if (i + 1) % 10000 == 0:
        print(
            f"Processed {i+1:,} rows | "
            f"total tokens: {total_tokens:,} | "
            f"saved rows: {row_idx:,} | "
            f"buffer tokens: {len(buffer):,}"
        )

# flush sisa akhir
buffer, row_idx = flush_buffer_to_memmap(buffer, arr, row_idx, SEQ_LEN)
arr.flush()

print(f"\nTotal saved rows: {row_idx:,}")
print(f"Final shape: ({row_idx}, {SEQ_LEN})")

# simpan final tanpa baris kosong
final_arr = np.memmap(tmp_path, dtype=np.int32, mode="r", shape=(MAX_ROWS_ESTIMATE, SEQ_LEN))
final_compact = np.array(final_arr[:row_idx])

np.save(OUTPUT_NPY, final_compact)

del arr
del final_arr
os.remove(tmp_path)

print("Saved to:", OUTPUT_NPY)
