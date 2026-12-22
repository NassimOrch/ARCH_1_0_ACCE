


# ARCH_1_0_ACCE

### Adaptive Causal Correction and Distributed Attention

**An experimental multi-level neural architecture integrating ARCH 1.0 with ACCE attention mechanisms.**

Author: **Bensalem Nassim**

Release: `ARCH_1_0_ACCE_RELEASE`

Licensing terms: `ARCH-ACCE-01` (individualized signed agreement required)

Status: Research implementation

---

## 1. What is ARCH_1_0_ACCE?

ARCH_1_0_ACCE is an experimental neural language model based on the ARCH 1.0 architecture, integrating a new attention mechanism family called **ACCE (Adaptive Causal Correction and Distributed Attention)**.

The project explores an alternative approach to conventional attention mechanisms through multi-level representations, contextual processing, causal correction fields, and distributed attention-head allocation.

Instead of relying exclusively on a conventional attention layer, ARCH combines several interacting representation and processing mechanisms.

ACCE introduces two complementary approaches:

- ACCE-C: attention with causal corrections.
- ACCE-D: globally distributed attention heads.

The release provides actual trained model checkpoints and an executable implementation of these approaches within ARCH 1.0.

**Important:** This release is ARCH 1.0 + ACCE. It is not ARCH 3.0.

---

## 2. What is ARCH?

ARCH is a multi-level neural architecture designed to explore hierarchical representations, dynamic token structures, contextual relationships, and alternative mechanisms for processing information.

Its central idea is to represent input information at multiple interconnected levels rather than treating each token as a single isolated representation.

The implemented ARCH 1.0 pipeline includes:

- DynamicCharTokenizer.
- DToken multi-level representations.
- dTokSpace.
- HLCTC-S.
- DperD.
- SuperAttention.
- Attention-Revers.
- CCM.
- CRC.
- MPS-ADN.
- NUCLEUS-6 local integrity mechanisms.

### Main representation levels

| Level | Description |
|---|---|
| CHAR | Character-level representation |
| ST | Local character-context representation |
| EMB | Word-prefix embedding representation |
| HME | Hierarchical contextual representation |
| META | Orthographic and structural metadata |

These representations form the input to the ARCH contextual processing pipeline.

---

## 3. What is ACCE?

**ACCE stands for Adaptive Causal Correction and Distributed Attention.**

ACCE is an attention mechanism family designed to process multiple representation levels while controlling the computational cost of attention.

Its objective is to explore alternatives to independently executing a complete attention mechanism for every representation level.

ACCE has two principal implementations.

### 3.1 ACCE-C — Causal Correction Attention

ACCE-C uses:

1. One primary dense causal attention mechanism.
2. Auxiliary representation levels.
3. Low-rank causal correction fields.
4. Learnable gates.
5. Uncertainty-related estimates.
6. Context-dependent correction weighting.
7. Aggregate correction clipping.

The auxiliary levels contribute corrections to the primary attention output.

The corrections use causal prefix accumulation, avoiding a separate dense T×T attention matrix for each auxiliary representation.

Two integrated variants are provided:

- `acce_c_emb`: EMB is the primary attention representation.
- `acce_c_st`: ST is the primary attention representation.

### 3.2 ACCE-D — Distributed Attention Heads

ACCE-D distributes a fixed global attention-head budget across multiple DToken representation levels.

Instead of allocating a complete independent attention-head set to every level, it distributes the available heads across selected representations.

The ARCH 1.0 implementation uses:

- CHAR.
- ST.
- EMB.
- HME.

The implementation uses four total attention heads and a total Q/K/V width of 64 channels.

META remains part of the broader ARCH processing architecture but receives no attention head in this ACCE-D configuration.

The objective is to reduce redundant attention computation while retaining information from multiple representation levels.

---

## 4. How ACCE integrates with ARCH

ACCE does not replace the entire ARCH architecture.

It replaces the SuperAttention sublayer in the three integrated ACCE model variants.

The other ARCH mechanisms remain part of the processing pipeline.

### Simplified architecture

```text
Input Text
    |
    v
DynamicCharTokenizer
    |
    v
DToken
    |
    +---- CHAR
    +---- ST
    +---- EMB
    +---- HME
    +---- META
    |
    v
dTokSpace
    |
    v
HLCTC-S
    |
    +--------------------------+
    |                          |
    v                          v
  DperD                    ACCE-C / ACCE-D
                               |
                               v
                         Contextual Output
    |                          |
    +--------------------------+
    |
    v
Attention-Revers
    |
    v
CCM
    |
    v
CRC
    |
    v
MPS-ADN
    |
    v
HME Refinement
    |
    v
Character Decoder
    |
    v
Autoregressive Generation
```

The original SuperAttention implementation is retained as a reference and training teacher.

It is not instantiated in the ACCE inference paths.

---

### 5. Complete model releases

The complete trained ARCH 1.0 + ACCE model files
are distributed through the official **GitHub Releases**
of this repository.

The source-code repository and the model release
archives are separate distribution components.

Consult the Releases section to obtain the complete
model archive, including the trained checkpoints
for the five model variants:

- `super_attention`
- `super_finetuned`
- `acce_c_emb`
- `acce_c_st`
- `acce_d`

Each official model release should identify:

- The release version.
- The archive filename.
- The publication date.
- The corresponding SHA-256 checksum.
- The applicable license.

The complete trained models should be obtained
from the official releases rather than from
unofficial or modified copies.

This repository distributes the combined
ARCH 1.0 + ACCE package.

For the standalone ARCH 1.0 architecture without
the integrated ACCE package, consult the separate
`ARCH_1_0` repository.

---

## 6. Model specifications

| Specification | Value |
|---|---:|
| Base architecture | ARCH 1.0 |
| Original parameters | 151,182 |
| ACCE-D parameters | 102,030 |
| Hidden dimension | 64 |
| Context window | 64 characters |
| Vocabulary size | 154 |
| Tokenization | Unicode character-level |
| Training device | CPU |
| Training framework | PyTorch |

The model is a relatively small experimental research model.

It is not a large-scale pretrained language model.

---

## 7. Experimental results

The following measurements were obtained from the supplied research release.

| Model | Parameters | Validation CE | Median forward latency |
|---|---:|---:|---:|
| SuperAttention | 151,182 | 2.59706 | 3.630 ms |
| SuperAttention fine-tuned | 151,182 | 2.59123 | 3.810 ms |
| ACCE-C-EMB | 145,110 | 2.61352 | 5.741 ms |
| ACCE-C-ST | 145,110 | 2.59602 | 4.312 ms |
| ACCE-D | 102,030 | 2.60973 | 2.961 ms |

### Main observation

ACCE-D reduces the measured median full-model forward latency by approximately 18.4% compared with the original SuperAttention model.

It also reduces the parameter count by approximately 32.5%.

However, its validation cross-entropy is slightly worse than the original model.

ACCE-C-ST maintains validation cross-entropy close to the original model but has higher forward latency.

These observations are experimental results, not proof of general superiority.

### Experimental limitations

- One training seed.
- Small specialized training corpus.
- Short context window.
- Reused internal holdout.
- Limited number of training updates.
- No demonstrated general conversational capability.
- No evidence of universal performance improvement.

The model should be considered a research prototype.

---

## 8. Training and distillation

The integrated ACCE variants use the original SuperAttention mechanism as a frozen teacher during training.

The training process includes:

- Residual target generation.
- Per-level residual distillation.
- Aggregate attention-output distillation.
- Gate calibration.
- Next-character language-model loss.

The teacher is used during fine-tuning only.

The final ACCE inference models do not require the original teacher.

Each integrated ACCE variant received 120 training updates.

---

## 9. ACCE implementation kit

The separate `ACCE_IMPLEMENTATION_KIT` repository/package provides reference implementations of the ACCE mechanisms.

It includes:

```text
ACCE_IMPLEMENTATION_KIT/
|
+-- src/
|   +-- acce/
|       +-- modules.py
|
+-- tests/
|   +-- test_acce.py
|
+-- scripts/
|   +-- benchmark_synthetic.py
|
+-- docs/
|   +-- IMPLEMENTATION_FR.md
|   +-- IMPLEMENTATION_EN.md
|   +-- SYNTHETIC_BENCHMARK_FR.md
|   +-- SYNTHETIC_BENCHMARK_EN.md
|
+-- benchmark_summary.json
+-- benchmark_summary.csv
+-- README_FR.md
+-- README_EN.md
```

The kit contains standalone reference implementations of ACCE-C and ACCE-D.

It is not a separate complete ARCH model.

Its synthetic benchmarks isolate the attention subsystem and must not be interpreted as full-model performance measurements.

---

## 10. Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run automated tests:

```bash
PYTHONPATH=src pytest -q
```

Expected release validation:

- 17 tests passed for ARCH 1.0 + ACCE.
- 14 tests passed for the standalone ACCE implementation kit.

---

## 11. Interactive model usage

The release provides an interactive chat interface.

Examples:

```bash
PYTHONPATH=src python scripts/chat_acce.py --model acce_d
```

```bash
PYTHONPATH=src python scripts/chat_acce.py --model acce_c_st --prompt "In ARCH, Kan is used for"
```

```bash
PYTHONPATH=src python scripts/chat_acce.py --model super_attention --sample --prompt "The dTokSpace provides"
```

Available model identifiers:

```text
super_attention
super_finetuned
acce_c_emb
acce_c_st
acce_d
```

---

## 12. Research topics

ARCH 1.0 + ACCE explores the following research areas:

- Multi-level neural representations.
- Dynamic tokenization.
- Hierarchical contextual processing.
- Dynamic representation spaces.
- Causal attention mechanisms.
- Distributed attention-head allocation.
- Low-rank correction fields.
- Residual attention distillation.
- Gate calibration.
- Contextual relationships and resonance.
- Dynamic memory representations.
- Quantized latent representations.
- Computational efficiency.
- Neural architecture optimization.
- Alternative attention architectures.
- AI model adaptation and fine-tuning.

---

## 13. Intellectual property and licensing

ARCH 1.0 + ACCE is attributed to its author
and rights holder:

**Bensalem Nassim**

This repository distributes the integrated
ARCH 1.0 + ACCE package under the contractual
standard terms identified as:

`ARCH-ACCE-01` — Public Edition 1.1.

The unsigned standard-terms document is provided as:

`LICENCE_ARCH_1_0_ACCE.md`

**Important:** ARCH-ACCE-01 is not a self-executing
public license grant. Before copying, running, modifying,
redistributing, deploying or otherwise exercising rights
in the integrated package or ACCE materials, the user
must have an individualized written agreement identifying
the Licensee and exact package, incorporating these terms,
and signed by both parties. This requirement applies to
non-commercial and research use as well as commercial use.
Downloading or reading the public README or standard-terms
document does not itself create permission.

The license establishes the conditions governing:

- The scope of the combined ARCH 1.0 + ACCE materials.
- The permissions that may be granted by an executed
  individualized agreement.
- Conditional royalty-free commercial exploitation
  under that signed agreement.
- The aggregate commercial revenue threshold.
- Commercial authorization at or above the threshold.
- Attribution and redistribution.
- Derivative implementations and models.
- Protection of the original ARCH and ACCE materials.

Under an executed individualized agreement, commercial
exploitation is royalty-free only while aggregate Covered
Revenue attributable to the Licensed Technology remains
strictly below USD 1,000,000 during every rolling
twelve-month period. The threshold is not itself a grant
of permission and does not replace the required signed
agreement.

Once the threshold is reached or exceeded, free commercial
authorization is suspended. Commercial exploitation may
resume only under a new written agreement signed by both
parties.

### Relationship with the standalone ARCH 1.0 repository

The standalone ARCH 1.0 architecture is distributed
separately through the `ARCH_1_0` repository.

That repository is governed by:

`ARCH-CCL-1.1`

Its complete public license text is provided in the
separate `ARCH_1_0` repository as:

`LICENCE_ARCH_1.0.md`

The repository filename is `LICENCE_ARCH_1.0.md`;
the license identifier remains `ARCH-CCL-1.1`, Version 1.1.

The two repositories distribute distinct packages
and have separate applicable licenses.

`ARCH-ACCE-01` governs ordinary integrated operation,
modification and deployment of the combined ARCH 1.0
+ ACCE package, but only after the individualized
agreement described above has been signed.

`ARCH-CCL-1.1` governs use of original ARCH-only
materials extracted from the combined package and then
exercised independently without ACCE. The exact
standalone archive is embedded byte-for-byte in this
release at `docs/source_material/ARCH_1_0_MODEL_2026-12-18.zip`;
its SHA-256 is `c02c36cd32aa911ed7cb1a26293effc3d286b442382f15001c536347837b7e6e`,
matching the reference distribution in ARCH-CCL-1.1.

The CCL does not apply a second time merely because
ARCH components are present or executed as integrated
parts of the authorized combined package. Conversely,
extracting ARCH-only materials for independent use does
not authorize use of ACCE. ACCE source code, ACCE-C,
ACCE-D, the ACCE implementation kit and ACCE-dependent
derivatives remain governed by ARCH-ACCE-01 and require
the individualized signed agreement.

The two commercial thresholds are independent:
ARCH-CCL-1.1 measures the CCL Beneficiary Group's
worldwide Global Group Revenue from all business
activities, including unrelated revenue; ARCH-ACCE-01
measures Covered Revenue attributable to its Licensed
Technology. If the same group separately exercises
rights under both licenses, a receipt from the combined
package may be included once in each distinct test
because the CCL test is group-wide. It is not counted
twice within either test. This does not make the
integrated package CCL-licensed or permit double
licensing or charging for the same integrated act.

ARCH-ACCE-01 is an unsigned public set of contractual
standard terms requiring an individualized agreement;
it is not an OSI-approved Open Source License and is
not a public grant of rights.

Third-party software, libraries, datasets, models
and dependencies remain subject to their respective
licenses and rights.

Read the complete applicable license before using,
modifying, redistributing or commercially exploiting
any covered material.

---

## 14. Integrity and provenance

The release includes SHA-256 manifests to identify and verify its files.

The archive-level SHA-256 identifiers are:

| Package | SHA-256 |
|---|---|
| ARCH_1_0_ACCE_RELEASE.zip | `8b24d8328ef1eda5bd26e2f7af2236c970ac545bb808c23a5c2689bdf47d2353` |
| ACCE_IMPLEMENTATION_KIT.zip | `96d8edf19bd2239829624ed2fc565754ab6c103a41b5c3af546d983a5cd45f2f` |

These hashes identify the exact archives, not every possible future version.

---

## 15. Project objective

The long-term research objective of ARCH and ACCE is to investigate neural architectures capable of processing information through multiple interconnected representation levels while exploring more controlled and efficient attention mechanisms.

ACCE specifically investigates whether causal correction fields and globally distributed attention heads can reduce redundant attention computation while preserving useful information from multiple representations.

ARCH provides the broader architecture in which these mechanisms can be integrated and evaluated.

The current release is an experimental implementation and a foundation for further research.

---

## Author

**Bensalem Nassim**

Creator and author of the ARCH architecture and ACCE mechanisms described in the Licensed Materials.

Licensing contact:

nassimbensalem42@gmail.com

---

**ARCH 1.0 + ACCE — Research Release**

