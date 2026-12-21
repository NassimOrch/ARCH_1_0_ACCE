# ACCE integrated into ARCH 1.0 — implementation specification

## 1. Scope and status

This experiment applies ACCE to the actual **ARCH 1.0** code and checkpoint supplied in `source_arch.rar`, because `ARCH_3_0_RELEASE.zip` was not present in any accessible workspace during this run. This package is therefore not represented as ARCH 3.0.

The source model is a 151,182 learned-parameter character-level network (the `meta_table` tensor is a buffer, not a parameter), vocabulary 154, context 64, 125 training documents, 33 validation documents, and 22 internal-holdout documents. The original checkpoint remains unchanged at `artifacts/arch_model.pt`.

## 2. Original SuperAttention

`src/arch/cordes.py::SuperAttention` contains four independent Q/K/V branches (char, ST, EMB, HME), each with 4 heads of width 16 for `d_model=64`. Thus 16 attention heads are executed in total, and each level builds its own causal score matrix. Outputs are weighted by HLCTC weights over the first four levels and summed.

`DynamicTokenBuilder` creates five causal views:

| Index | View | Construction |
|---:|---|---|
| 0 | CHAR | character embedding |
| 1 | ST | causal width-3 convolution |
| 2 | EMB | current-word prefix mean followed by a projection |
| 3 | HME | local causal context mean |
| 4 | META | projected orthographic features |

The model also retains dTokSpace, HLCTC-S, DperD, Attention-Revers, CCM/CRC, MPS-ADN and HME-refine; those inherited modules remain present in ACCE variants.

## 3. ACCE-C-EMB and ACCE-C-ST

`src/arch/acce.py::ACCECorrectionAttention` computes **one dense causal MHA** on the selected base level (`base_index=2` for EMB, `base_index=1` for ST). The other four views do not create any `T×T` score matrix.

For each auxiliary view:

1. Cross-level innovation: `e_l = LayerNorm(x_l - W_l x_base)`.
2. Low-dimensional rank-8 `q`, `k`, and `v` projections.
3. Causal accumulation `S_t = S_(t-1) + phi(k_t) v_t^T`, `z_t = z_(t-1) + phi(k_t)`, with `phi(x)=ELU(x)+1`.
4. Corrective context `c_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps)`.
5. Sigmoid gate, uncertainty estimate and projection back to width 64.
6. Individually and globally bounded corrections, weighted by HLCTC weights/masks.
7. Fusion `LayerNorm(A_base + clip(sum_l Delta_l))`.

ACCE-C contains exactly one `nn.MultiheadAttention`; correction branches use causal prefix states.

### ACCE-C residual distillation

The old SuperAttention is used as a **training-only teacher**. `SuperAttention.forward_with_level_outputs` exposes the raw outputs of its individual branches without changing its historical final output. The training script constructs weighted residual targets for each auxiliary level from `(A_l - A_base)` and exactly distributes the residual mass resulting from the legacy SuperAttention using only the first four levels and omitting META's weight. Per-level and aggregate Huber losses supervise the corrections. A third Huber term explicitly calibrates gates to the clipped relative magnitude of the teacher residual, $c_{l,t}=clip_{[0,1]}(||R_{l,t}||/(||A^T_{b,t}||+epsilon))$, with coefficient 0.10. This target measures relative correction strength, not a probability of truth. Earlier ACCE-C checkpoints without this term are retained as `best_residual_only.pt` historical variants; earlier aggregate-only checkpoints are retained as `best_aggregate_distill.pt`; `best.pt` contains the final recalibrated checkpoints. Aggregate attention-output distillation and next-character cross-entropy are also used.

Thus the corrections are trained toward an explicit teacher-derived residual target, rather than merely adding an unused module. At inference, an ACCE model neither loads nor calls the old SuperAttention teacher.

## 4. ACCE-D

ACCE-D preserves a total budget of **four heads**, allocated `[1,1,1,1,0]` across CHAR, ST, EMB, HME, META. META receives zero attention heads in this variant but remains available to the other ARCH mechanisms. With `d_model=64`, each head has exactly 16 channels and the summed Q/K/V widths across branches equal exactly 64. ACCE-D does not instantiate four full-width MHA layers; it projects one 16-channel head per allocated level, concatenates the four heads and applies one output projection.

This reduces attention work from 16 cumulative heads in original SuperAttention to four total heads. All other ARCH components are transferred and frozen during this experiment.

## 5. Transfer and training

- Starting point: historical `artifacts/arch_model.pt`.
- Shared weights: all compatible non-attention ARCH weights are copied exactly.
- ACCE-C: base-level Q/K/V and output projection are copied from the corresponding SuperAttention branch (EMB or ST); normalization is copied; correction projections are initialized with low amplitude.
- ACCE-D: one head per branch is initialized from the matching SuperAttention level; output projection is initialized from the corresponding output-projection columns.
- All inherited ARCH weights are frozen; only the replacement attention modules are trainable.
- 120 updates per variant, batch 12, sequence 64, AdamW, LR 3e-4, gradient clipping 1.0, seed derived from 20261220.
- Loss: next-character CE + 0.10 aggregate distillation; ACCE-C also adds 0.10 per-level residual loss + 0.10 aggregate residual loss.
- Validation CE checked at steps 30, 60, 90, and 120. Holdout is not used for selection.
- Additional control: SuperAttention fine-tuned for 120 updates with only its attention weights trainable, using the same CE and distillation toward the frozen reference.

## 6. Inference paths

```python
from arch import ARCHModel, DynamicCharTokenizer
# Construct with attention_mode='acce_c_emb', 'acce_c_st', or 'acce_d'.
# Strictly load the corresponding best.pt; see scripts/chat_acce.py.
```

The constructor does not create `super_attention` in ACCE models. The teacher is absent from the active inference graph.

## 7. Known limitations

- This is ARCH 1.0 (151k parameters), not ARCH 3.0.
- The tokenizer is Unicode character-level, not BPE or a general-purpose subword tokenizer.
- Context window is only 64 characters.
- The corpus is small and technical.
- Prompt/response quality remains weak and often incoherent; lower CE does not prove better conversation.
- ACCE-C adds projections/gates and remains slower at this context; ACCE-D is faster in repeated CPU timing but slightly worse in CE.
- The 22-document internal holdout had already been opened in the original ARCH 1.0 release; results here are reused diagnostics, not a newly sealed test.
