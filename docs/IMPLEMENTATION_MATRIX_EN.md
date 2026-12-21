# Implementation compliance matrix — ARCH 1.0 / 2.0

| Source element | Prototype status | Implementation / limitation |
|---|---|---|
| Dynamic keyboard / tokenizer | Partial | Unicode character tokenizer; no BPE. Vocabulary is fixed to training corpus; no hot addition of new characters. |
| Multi-level DToken | Implemented (operational approximation) | Five causal streams: char/st/emb/HME/meta. |
| HMCTC-char / st / emb / HME | Partial | Corresponding causal streams and projections; separate hierarchical bricks are not reproduced identically. |
| SHMEF | Not separately implemented | HME is represented as a local causal context, without an autonomous SHMEF module. |
| Dynamic dTokSpace | Implemented | Per-level codebooks, top-k selection, commitment/alignment loss. Plasticity occurs during training only, not in production inference. |
| Meta-space | Partial | Neural meta level plus hash-chain audit log; no full consensus protocol. |
| HLCTC / HLCTC-S | Implemented (minimal version) | Top-k level selection and char/st curriculum. |
| HLCTC-N / Immunity | Partial | Boolean arbiter over numerical integrity and input validity. |
| Super Attention | Implemented (causal reference) | Independent Q/K/V per char/st/emb/HME with causal mask; quadratic attention bounded by context window. |
| DperD | Implemented (simplified) | Four latent blocks with top-2 activation. |
| Attention-Revers | Implemented (local) | Local causal force field; no Q/K/V within this branch. |
| CCM cords / tension / resonance / CRC | Implemented (reference) | Closed-form resonance recurrence, competition, pre-alignment and CRC. |
| CordeDLia position/orientation/tension/colour/heat | Partial | Five fields computed for local interactions; global differential geometry/topology are not modeled. |
| Topological cord fusion | Not implemented | No explicit epsilon-threshold fusion between cord nodes. |
| MPS-ADN | Implemented (simplified) | Four quantized projections and latent reconstruction. |
| Hot embeddings | Partial | Codebooks and latent reconstruction; no evolving online brick store. |
| Encirclement / snapshots / advanced activation | Partial | Top-k masks; not the full encirclement logic or versioned inference snapshots. |
| VPU | No hardware implementation | Operations are CPU PyTorch tensors, with no dedicated vector processor. |
| NUCLEUS-6 | Partial | Local TSN, Sandbox, Phase-0, COF LRU, ADN hashing, immunity and MetaSpace hash-chain. |
| PKI / quorum / distributed sandbox | Not implemented | NUCLEUS-6 is not a distributed or certified system. |
| KAN / RAG / LoRA / distillation | Not implemented | Separate theoretical variants outside this first reference implementation. |

Unimplemented items are not hidden behind fallbacks and are not claimed as delivered.

**Training note:** phases 2 and 3 use the same full configuration and the same composite loss. Phase 3 is a full-model continuation with CCM/CRC active, not a separate CRC-only calibration objective as suggested by the source pipeline.
