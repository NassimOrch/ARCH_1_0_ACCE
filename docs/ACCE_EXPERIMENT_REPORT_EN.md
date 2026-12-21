# Experimental report — ACCE on ARCH 1.0

**Release:** ARCH 1.0 + ACCE research build  
**Date:** 20 December 2026  
**Hardware:** CPU, 2 threads, PyTorch 2.10.0+cpu  
**Status:** three ACCE variants integrated and trained; 120 prompt/response generations recorded; quality result is inconclusive, with a modest latency reduction from ACCE-D.

## 1. Actual scope

`ARCH_3_0_RELEASE.zip` was not accessible in the system workspace after a global search. As explicitly requested, the fallback was used: the actual model modified is **ARCH 1.0** extracted from `source_arch.rar`. This report does not describe ARCH 3.0.

The original model has 151,182 learned parameters, a 154-character vocabulary, 64-character context, 125 training documents and 33 validation documents. The internal holdout contains 22 documents and was already evaluated in the original release; results below are reused diagnostics, not a newly sealed test.

## 2. Compared variants

1. `super_attention`: original historical checkpoint, no additional updates.
2. `super_finetuned`: adaptation control, 120 updates with only SuperAttention parameters trainable.
3. `acce_c_emb`: one dense MHA on EMB plus four causal correction fields from CHAR/ST/HME/META.
4. `acce_c_st`: one dense MHA on ST plus corrections from CHAR/EMB/HME/META.
5. `acce_d`: four global heads distributed `[1,1,1,1,0]` across CHAR/ST/EMB/HME; META receives no ACCE-D attention head but remains active in other ARCH mechanisms.

For ACCE variants, old SuperAttention is not instantiated in the inference model. It is used as a frozen teacher during fine-tuning only.

## 3. Transfer and training

Each variant received 120 updates, batch 12, sequence length 64, AdamW, learning rate 3e-4, gradient clipping 1.0. Inherited non-attention weights were copied from the historical checkpoint and frozen. Only the replacement attention module was optimized.

ACCE-C used aggregate teacher-output distillation and per-level residual targets computed from raw SuperAttention branch outputs:

\[
R_{\ell,t}=w_{\ell,t}(A_{\ell,t}-A_{b,t})+s_{\ell,t}(\sum_{j<4}w_{j,t}-1)A_{b,t}.
\]

The weights \(s_{\ell,t}\) distribute the residual-mass term among the teacher-supervised auxiliary branches. META has no historical SuperAttention branch and receives a zero direct residual target, but its correction remains subject to next-character loss and aggregate distillation. Per-level and global Huber losses supervise the corrections. A third Huber term explicitly calibrates each gate to the clipped relative magnitude of its teacher residual, $c_{l,t}=clip_{[0,1]}(||R_{l,t}||/(||A^T_{b,t}||+epsilon))$, with coefficient 0.10.

ACCE-D uses aggregate attention-output distillation and next-character CE. `super_finetuned` is a 120-update control with only SuperAttention parameters trainable.

## 4. Matched evaluation

All models were evaluated on **the same 64 deterministic validation batches** and the same 64 diagnostic internal-holdout batches, 49,152 target characters per split and model. No checkpoint was selected on the holdout. Variant selection used validation only.

| Model | Parameters | Validation CE | Validation PPL | Reused holdout CE | Holdout PPL | Median forward (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Original SuperAttention | 151,182 | 2.59706 | 13.4242 | 2.67130 | 14.4587 | 3.630 |
| Fine-tuned SuperAttention | 151,182 | **2.59123** | **13.3462** | **2.66532** | **14.3725** | 3.810 |
| ACCE-C-EMB | 145,110 | 2.61352 | 13.6470 | 2.68958 | 14.7255 | 5.741 |
| ACCE-C-ST | 145,110 | 2.59602 | 13.4102 | 2.66962 | 14.4345 | 4.312 |
| ACCE-D | 102,030 | 2.60973 | 13.5954 | 2.68301 | 14.6291 | **2.961** |

Latency: batch 1, sequence length 64, CPU with two threads; three independent rounds, each with 8 warmups and 40 timed measurements. Table values are the median of the three per-model round medians; time includes the complete ARCH forward pass, not only the attention kernel. Round ranges are available in `reports/acce_latency_repeats.json`.

## 5. Interpretation

- ACCE-D is about **18.4% faster** than original SuperAttention in full-model forward and about 22.3% faster than fine-tuned SuperAttention, using repeated medians. It has 32.5% fewer parameters than the historical model. In exchange, its validation CE is 0.01267 nats/character worse than original SuperAttention and 0.01850 worse than the fine-tuned control.
- ACCE-C-EMB is about 58.2% slower than original SuperAttention in full forward and its CE is 0.01647 worse.
- ACCE-C-ST is nearly tied with original SuperAttention on validation (difference -0.00104) and reused holdout (difference -0.00168), but its forward pass is about 18.8% slower. It does not beat the fine-tuned SuperAttention control in CE.
- Fine-tuned SuperAttention has the best CE in this experiment. This indicates that part of the variation comes from fine-tuning, not necessarily from the new architecture.

The differences are small and only one seed was used. No statistically robust superiority claim is justified. ACCE-D offers an interesting speed/parameter tradeoff, but its small CE degradation must remain visible.

## 6. Actual prompt/response generations

A 12-prompt French/English suite was run on five models and two decoding modes:

- greedy (argmax);
- sampling (temperature 0.85, top-k 24, seed 987654321).

Each continuation is limited to 72 characters. **120 actual outputs** are preserved, including exact prompt, response, generated IDs, latency, throughput and checkpoint SHA-256. Files:

- `reports/acce_prompt_responses.jsonl` — complete machine-readable log;
- `reports/acce_prompt_responses.txt` — readable transcript;
- `reports/acce_prompt_responses.csv` — table;
- `reports/prompt_responses/{greedy,sample}/` — individual JSON records per prompt and model.

Outputs remain mostly fragmentary and repetitive. ACCE-D is the fastest generation variant (about 0.226 s greedy and 0.229 s sampled per 72-character response in this measurement), while both ACCE-C variants are slower. None of the models can be described as a functional conversational assistant based on these outputs.

## 7. Tests and verification

- 17 tests pass: 8 original ARCH 1.0 tests, 8 ACCE integration tests, and 1 strict checkpoint-loading test.
- Forward and backward tested for ACCE-C-EMB, ACCE-C-ST and ACCE-D.
- Causality tests perturbing future suffixes.
- Check that ACCE-C contains exactly one dense MHA.
- Check that ACCE-D total head budget is 4 and total Q/K/V width is 64, not four full-width projections.
- Parity test: `SuperAttention.forward` and `forward_with_level_outputs()[0]` produce identical outputs.
- Strict loading of all five final checkpoints.
- Prompt log: 120/120 records and checkpoint hashes verified.

## 8. Limitations

1. This result is for ARCH 1.0, not ARCH 3.0.
2. The model has 151k parameters and character-level output; it is not a 125M-parameter LLM.
3. The corpus is small and specialized.
4. The internal holdout is reused, not newly sealed.
5. One seed only; no confidence intervals or independent replications.
6. Generated answers remain poorly intelligible; better CE does not imply conversational ability.
7. Latency is CPU, batch 1 and short context; other hardware may differ.

## Conclusion

ACCE is now connected to the actual ARCH 1.0 computation graph: ACCE-C uses one dense attention plus four causal correction fields; ACCE-D distributes a global four-head budget across levels. Both variants were trained and tested. In this experiment, ACCE-D modestly reduces compute time and parameter count but slightly degrades CE; ACCE-C-ST nearly preserves SuperAttention CE but is slower. **This is a nuanced research result, not definitive validation of ACCE and not a modification of ARCH 3.0.**
