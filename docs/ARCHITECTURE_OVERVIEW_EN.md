# Software architecture — ARCH 1.0 / 2.0 (research reference)

## Pipeline

```text
Unicode text
  -> DynamicCharTokenizer (no BPE)
  -> DToken: char | st | emb | HME | meta
  -> dTokSpace: codebooks + sparse top-k assignment
  -> HLCTC-S: active-level selection/weights
       |-> Super Attention: causal Q/K/V per char/st/emb/HME
       |-> DperD: latent block selection
       |-> Attention-Revers: local cord geometry
  -> CCM: attraction + recurrent resonance + tension + competition
  -> CRC: resonance-field aggregation
  -> MPS-ADN: quantized projections + reconstruction
  -> HME refinement
  -> normalization + character decoder
  -> autoregressive generation
```

## DToken levels

At each sequence position, the builder computes five causal representations:

- `char`: Unicode character embedding.
- `st`: three-character convolution with left-only padding; no future character influences the current position.
- `emb`: current-word prefix mean through the current position.
- `HME`: bounded causal context mean.
- `meta`: orthographic features (normalized codepoint, alphabetic, digit, space, uppercase, punctuation).

The stacked tensor has shape `[batch, time, 5 levels, dimension]`.

## dTokSpace

For each level, `dTokSpace` has a trainable prototype dictionary. A projected query is compared with normalized prototypes, top-k values are selected and combined by softmax. The prototype aligns the level representation; commitment/codebook terms form an auxiliary loss. This is a learned dynamic representation bank, not yet a persistent hot-editable production dictionary.

## HLCTC and DperD

`HLCTC-S` produces context-dependent weights over active levels. During stabilization phase 1, only char/st are allowed; phase 2/3 use top-4 selection. `DperD` partitions the hidden dimension into four blocks and selects top-2 with learned weights.

## Super Attention and Attention-Revers

Both mechanisms are present in the pipeline:
- `SuperAttention` has independent Q/K/V projections for char, st, emb and HME, with a causal triangular mask and HLCTC weighting.
- `AttentionReverse` computes position, orientation, tension, colour and heat fields. Local force is `tau_j * exp(-d_colour) / (d_C² + eps)` and is normalized only across previous positions.

The first branch follows the multi-scale operator defined in Arch 1.0; the second is a local computational approximation of the cord relations in Arch 2.0. Their coexistence has computational cost and does not prove acceleration over a Transformer.

## CCM / CRC

Each cord has attraction `a`, resonance `r`, tension `tau` and energy. Resonance follows `r_t = gamma r_(t-1) + phi_t`; the implementation uses its exact closed form. A softmax competition weights the five levels, after which the pre-aligned result and CRC are aggregated.

## MPS-ADN and safety

MPS-ADN maps the latent state into four quantized code views and reconstructs it. NUCLEUS-6 is a local guard layer: input inspection, conservative normalization, finite-tensor checks, a bounded LRU cache, SHA-256 fingerprinting and a hash-chained audit log. It is neither a safety certification nor a distributed consensus system.

## Tested invariants

Tests cover tokenizer round-trip, no-future leakage in DToken, Attention-Revers and Super Attention, tensor shapes, numerical stability, CCM recurrence, a complete forward/backward pass and the NUCLEUS-6 input guard.
