# AuraLLM Monorepo

Monorepo ini menyatukan semua pipeline AuraLLM dalam satu project:

- `aura-core/` : core model package (`aurallm`)
- `aura-data/` : data preparation / translation scripts
- `aura-tokenizer/` : tokenizer training scripts
- `aura-train/` : pretokenize + pretraining engine
- `aura-validation/` : evaluasi checkpoint (loss/perplexity)
- `train_colab.ipynb` : satu entrypoint training untuk Google Colab
- `train_kaggle.ipynb` : satu entrypoint training untuk Kaggle Notebook

## Quick Start (Local atau Colab)

```bash
pip install -r requirements.txt
# untuk Colab: buka dan jalankan train_colab.ipynb
```

## Struktur Workflow

1. Data preparation di `aura-data/`
2. Tokenizer build/update di `aura-tokenizer/`
3. Pretokenize dataset ke `.npy` via `aura-train/pretokenize_engine.py`
4. Pretraining via `aura-train/train_engine.py`
5. Validation via `aura-validation/validate_engine.py`

## Contoh Command Terpisah

```bash
python aura-train/pretokenize_engine.py \
  --dataset-name AuraLLM/aura-pretrain-id \
  --tokenizer-dir aura-train/aura_tokenizer_v2 \
  --output-npy artifacts/tokens/aura_tokens_256.npy

python aura-train/train_engine.py \
  --input-npy artifacts/tokens/aura_tokens_256.npy \
  --checkpoint-dir artifacts/checkpoints \
  --preset micro --epochs 3

python aura-validation/validate_engine.py \
  --checkpoint-path artifacts/checkpoints/pretrain_best.pt \
  --input-npy artifacts/tokens/aura_tokens_256.npy
```

