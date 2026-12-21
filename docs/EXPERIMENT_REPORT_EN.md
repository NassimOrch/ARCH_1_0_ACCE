# ARCH experiment report — training and generation

Execution date: 18 December 2026. Runtime platform: CPU only, PyTorch 2.10.0+cpu.

## Objective

Build a testable software reference from the central mechanisms in `Arch_1_0.tex` and `Arch_2_0.tex`, train a causal character model on the supplied sources, and measure validation, an internal holdout, and generation. This report does not equate software implementation with validation of the underlying theoretical claims.

## Corpus and data split

The supplied `SondeOps_model_0.zip` contains 147 TRAIN documents and 33 VALIDATION documents according to the included audit and JSONL files. The audit refers to a 76-document OOD set, but the corresponding file is absent from the extracted model archive and the complete supplied archives inspected. No OOD score is reported.

Before the first training run, 22 complete documents were held out from the 147 TRAIN documents as `holdout_internal`; 125 remained in `train.jsonl`. The 33 source VALIDATION documents were retained for checkpoint selection. Source SHA-256 values are recorded in `data/splits.json`. Fit, internal holdout, and validation SHA lists do not overlap.

Other datasets under `dataset/` were not blindly mixed into the general language corpus: the batch set is highly repetitive and contains an invalid JSON line; the inspected Screenplay sample shows extensive repetition and only a small number of distinct conversational bodies. These auxiliary sets require a dedicated audit, deduplication, license review and task definition.

## Configuration

- Tokenizer: Unicode character-level, no BPE.
- Hidden width: 64.
- Context window: 64 characters.
- dTokSpace: 16 prototypes per level, top-3 selection.
- Super Attention: 4 heads, 4 levels (char/st/emb/HME), causal mask.
- Attention-Revers: local window of 8 previous positions.
- DperD: 4 blocks, top-2 selection.
- MPS-ADN: 4 views, code dimension 8, codebook size 32.
- Batch: 16 sequences.
- Optimizer: AdamW, learning rate 3e-4, weight decay .01, gradient clipping 1.0.
- Curriculum: 200 updates each in phase 1 (char/st), phase 2 (full hierarchy), and phase 3 (full-model continuation). Phase 3 uses the same composite loss; it is not a separate CRC-only calibration objective.
- Trainable parameters: 151,182.
- Total training: 600 updates.

## Measured results

| Metric | Result |
|---|---:|
| Best validation cross-entropy (checkpoint selection) | 2.557749 |
| Final validation, 24 batches | 2.619387 |
| Internal holdout, 64 batches of 16 × 64 | 2.668962 |
| Holdout perplexity (`exp(CE)`) | 14.424995 |
| Saved generations | 66 |
| Generation target per case | 128 characters |
| Batched generated characters | 8,448 |
| CPU batched generation rate | 566.83 characters/s |

The checkpoint used for the evaluation was selected by the lowest recorded validation loss in phase 3. The internal holdout was accessed after the model was frozen, once, for the reported evaluation. It was not used for hyperparameter selection.

## Generation quality

The outputs were inspected and remain frequently incoherent (word fragments, malformed lexical sequences, unreliable sentences). Lower cross-entropy shows that the model learns statistical regularities in the corpus; it does not demonstrate that the model can answer questions correctly. All 66 cases (prompt, reference continuation and generated response) are preserved in `generation_review.txt` and `generation_review.jsonl`.

The chat interface is therefore a reproducible test bench for inspecting behavior, not a production-ready assistant.

## Scientific integrity and limitations

- Trained from scratch; no 269 MB pretrained checkpoint was used.
- No absent OOD dataset was reconstructed or simulated.
- No controlled Transformer baseline benchmark was run.
- The 566.83 characters/s rate is measured on a batch on this CPU; no relative speedup is claimed.
- Dedicated VPU hardware, KAN/RAG/LoRA, multi-model distillation, full topological cord fusion, full online plasticity, distributed PKI/quorum and multi-agent sandbox are not delivered.
- AGI, superiority, latency-reduction and robotics claims remain untested.

## Reproduction

From the project root:

```bash
python scripts/train.py --steps 200 --batch-size 16 --seq-len 64 --d-model 64
python -m pytest -q tests
python scripts/evaluate_holdout.py
python scripts/verify_release.py
```

Warning: `train.py` retrains from scratch and overwrites checkpoints. The evaluation script rewrites holdout files; do not use it as an optimization loop. The delivered results are the report files included in the archive.
