# OpenAI Parameter Golf Submission

**Track:** `track_10min_16mb` — best BPB in 10 minutes on 8×H100s, artifact ≤ 16 MB

| Metric | Value |
|--------|-------|
| `val_bpb` | 3.2064 *(1-GPU preliminary)* |
| Artifact size | 10.8 MB (67.5% of 16 MB budget) |
| Author | Vasilisa ([@stringchees](https://github.com/stringchees)) |

> The 3.2064 BPB is a 1-GPU, 10-minute preliminary result (~80M training tokens). The target on 8×H100s with ~1.9B tokens is **< 1.05 BPB**.

## Approach

Training uses a GDN-Hybrid architecture with parallel attention+MLP branches, learned scalar residual lambdas, and depth-aware 1/√(L+1) scaling. Sliding Window Attention (window=256, 4 sink tokens) with 11-block weight-shared depth recurrence ×2. Partial RoPE (16/64 dims), gated MLP with LeakyReLU(0.75)², per-block QK gain (init 5.25), logit softcap 30.0. Int6 QAT (final 15%) + GPTQ-lite clip search, EMA decay=0.997, int8+zlib serialization (~10.8MB). Score-first TTT with LoRA rank-4 on last 2 blocks, stride-64 sliding window eval. Muon momentum=0.99 + Adam for embeddings, SP8192 tokenizer.

## Techniques (18 stacked)

1. GDN-Hybrid blocks with learned scalar `resid_lambda_attn` / `resid_lambda_mlp`
2. Sliding Window Attention window=256, sink=4
3. Depth recurrence ×2 with shared weights
4. Parallel residuals (attn+MLP see same normed input)
5. Partial RoPE — first 16 of 64 head dims
6. Gated MLP with LeakyReLU(0.75)² activation
7. Per-block scalar QK gain init 5.25
8. Logit softcap 30.0
9. Depth-aware residual scale 1/√(layer\_idx+1)
10. int6 QAT with STE in final 15% of training
11. GPTQ-lite post-training clip search (5 percentiles)
12. EMA decay=0.997
13. Score-first TTT — LoRA rank-4 on last 2 blocks' `out_proj`
14. Parallel Muon momentum=0.99 warmed from 0.92
15. Adam for embeddings/scalars, wd=0.04
16. SP8192 tokenizer
17. Sliding window eval stride=64 with TTT
18. int8+zlib serialization

## Full Run (8×H100)

```bash
RUN_ID=winning_play_v1 \
DATA_PATH=./data/datasets/fineweb10B_sp8192 \
TOKENIZER_PATH=./data/tokenizers/fineweb_8192_bpe.model \
VOCAB_SIZE=8192 \
MAX_WALLCLOCK_SECONDS=600 \
torchrun --standalone --nproc_per_node=8 \
  records/track_10min_16mb/2026-04-winning-play/train_gpt.py
```

SP8192 data: `kevclark/parameter-golf` on HuggingFace.

## Requirements

```
torch>=2.8.0
sentencepiece>=0.1.99
numpy>=1.24.0
zstandard>=0.21.0
```
