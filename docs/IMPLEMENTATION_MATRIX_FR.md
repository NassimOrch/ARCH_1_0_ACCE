# Matrice de conformité — ARCH 1.0 / 2.0

| Élément des sources | État dans le prototype | Réalisation / limite |
|---|---|---|
| Clavier / tokenizer dynamique | Partiel | Tokenizer Unicode caractère ; pas de BPE. Vocabulaire fixé au corpus d’entraînement ; pas d’ajout de nouveaux caractères à chaud. |
| DToken multi-niveaux | Implémenté (approximation opérationnelle) | 5 flux causaux char/st/emb/HME/meta. |
| HMCTC-char / st / emb / HME | Partiel | Flux et projections causaux correspondants ; briques hiérarchiques séparées non reproduites à l’identique. |
| SHMEF | Non implémenté séparément | HME est représenté par un contexte causal local, sans module SHMEF autonome. |
| dTokSpace dynamique | Implémenté | Codebooks par niveau, top-k, engagement/alignment. Plasticité uniquement par apprentissage, pas d’auto-adaptation en production. |
| Meta-space | Partiel | Niveau meta neuronal + journal hash-chain ; pas de protocole complet de consensus. |
| HLCTC / HLCTC-S | Implémenté (version minimale) | Sélection top-k des niveaux et curriculum char/st. |
| HLCTC-N / Immunity | Partiel | Arbitre booléen sur intégrité numérique et validité d’entrée. |
| Super Attention | Implémenté (référence causale) | Q/K/V indépendant par char/st/emb/HME et masque causal ; attention quadratique limitée par la fenêtre de contexte. |
| DperD | Implémenté (simplifié) | 4 blocs latents, top-2 activation. |
| Attention-Revers | Implémenté (local) | Champ de force local causal, sans Q/K/V dans cette branche. |
| Cordes CCM / tension / résonance / CRC | Implémenté (référence) | Récurrence de résonance fermée, compétition, pré-alignement et CRC. |
| CordeDLia position/orientation/tension/couleur/chaleur | Partiel | Les cinq champs sont calculés pour les interactions locales ; géométrie différentielle et topologie globale non modélisées. |
| Fusion topologique de cordes | Non implémenté | Pas de fusion explicite à seuil epsilon entre nœuds de cordes. |
| MPS-ADN | Implémenté (simplifié) | 4 projections quantifiées et reconstruction latente. |
| Embeddings à chaud | Partiel | Codebooks et reconstruction latente ; pas de magasin de briques en ligne évolutif. |
| Encerclement / snapshots / activation avancée | Partiel | Masques top-k contrôlés ; pas de toute la logique d’encerclement ni snapshots versionnés en inférence. |
| VPU | Non implémenté matériellement | Les opérations sont des tenseurs PyTorch CPU, sans moteur vectoriel dédié. |
| NUCLEUS-6 | Partiel | TSN, Sandbox, Phase-0, COF LRU, ADN hash, immunity et MetaSpace hash-chain locaux. |
| PKI / quorum / sandbox distribué | Non implémenté | NUCLEUS-6 n'est pas un système distribué ou certifié. |
| KAN / RAG / LoRA / distillation | Non implémenté | Variantes séparées des textes théoriques, hors de cette première référence. |

Les éléments « non implémentés » ne sont pas masqués derrière des fallbacks et ne sont pas revendiqués comme livrés.

**Note entraînement :** les phases 2 et 3 activent la même configuration complète et partagent la même perte composite. La phase 3 est une continuation du modèle complet avec CCM/CRC actifs, pas une calibration CRC isolée distincte de la spécification recommandée.
