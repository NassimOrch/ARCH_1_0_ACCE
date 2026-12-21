# ACCE intégrée à ARCH 1.0 — spécification d'implémentation

## 1. Périmètre et statut

Cette expérience applique ACCE au vrai code et au checkpoint **ARCH 1.0** fourni dans `source_arch.rar`, parce que `ARCH_3_0_RELEASE.zip` n'était pas présent dans les espaces accessibles à cette exécution. Le paquet ne prétend donc pas être une version ARCH 3.0.

Le modèle d'origine est un réseau caractère-par-caractère de 151 182 paramètres appris (le tenseur `meta_table` est un buffer, pas un paramètre). Vocabulaire 154, contexte 64, 125 documents train, 33 validation, 22 holdout interne. Le checkpoint de départ est conservé sous `artifacts/arch_model.pt` sans modification.

## 2. SuperAttention originale dans le modèle source

`src/arch/cordes.py::SuperAttention` contient quatre branches indépendantes Q/K/V (char, ST, EMB, HME), chacune avec 4 têtes de largeur 16 pour `d_model=64`. Le nombre total de têtes exécutées est donc 16 ; chaque niveau construit sa propre matrice de scores causale. Les sorties sont pondérées par les poids HLCTC sur les quatre premiers niveaux puis additionnées.

`DynamicTokenBuilder` construit cinq vues causales :

| Index | Vue | Construction |
|---:|---|---|
| 0 | CHAR | embedding du caractère |
| 1 | ST | convolution causale de largeur 3 |
| 2 | EMB | moyenne préfixe du mot courant, puis projection |
| 3 | HME | moyenne causale de contexte local |
| 4 | META | caractéristiques orthographiques projetées |

Le modèle utilise aussi dTokSpace, HLCTC-S, DperD, Attention-Revers, CCM/CRC, MPS-ADN et HME-refine ; ces modules hérités restent présents dans les variantes ACCE.

## 3. ACCE-C-EMB et ACCE-C-ST

`src/arch/acce.py::ACCECorrectionAttention` calcule **une seule MHA dense causale** sur le niveau de base (`base_index=2` pour EMB, `base_index=1` pour ST). Les quatre autres vues ne créent aucune matrice de scores `T×T`.

Pour chaque vue auxiliaire :

1. Innovation inter-niveaux : `e_l = LayerNorm(x_l - W_l x_base)`.
2. Projections basses dimensions `q`, `k`, `v` de rang 8.
3. Accumulation causale `S_t = S_(t-1) + phi(k_t) v_t^T`, `z_t = z_(t-1) + phi(k_t)`, avec `phi(x)=ELU(x)+1`.
4. Contexte correctif `c_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps)`.
5. Gate sigmoïde, estimateur d'incertitude et projection vers la dimension 64.
6. Correction bornée individuellement et globalement, pondérée par les poids/masques HLCTC.
7. Fusion `LayerNorm(A_base + clip(sum_l Delta_l))`.

Le module ACCE-C contient exactement une `nn.MultiheadAttention`; les branches correctives utilisent des états préfixes causaux.

### Distillation résiduelle ACCE-C

L'ancienne SuperAttention est utilisée comme **enseignant uniquement pendant l'entraînement**. `SuperAttention.forward_with_level_outputs` expose sans modifier la sortie historique les sorties brutes de chaque branche. Le script construit pour chaque niveau auxiliaire une cible résiduelle pondérée à partir de `(A_l - A_base)`, et distribue exactement le terme de masse résiduelle provenant du fait que l'ancienne SuperAttention n'utilise que les quatre premiers niveaux et omet le poids META. Une perte Huber par niveau et une perte Huber agrégée supervisent les corrections. Une troisième Huber loss calibre explicitement chaque gate à la magnitude relative bornée du résidu enseignant : $c_{\ell,t}=\operatorname{clip}_{[0,1]}(\|R_{\ell,t}\|/(\|A^T_{b,t}\|+\epsilon))$, avec un coefficient de 0,10. Cette cible mesure une force relative de correction et n'est pas une probabilité de vérité. La distillation globale de la sortie d'attention et la cross-entropy du prochain caractère sont également utilisées. Les anciens checkpoints C sans ce terme sont conservés sous `best_residual_only.pt` pour traçabilité ; les checkpoints issus de la première distillation agrégée sont conservés sous `best_aggregate_distill.pt` ; les `best.pt` sont les checkpoints recalibrés finaux.

La méthode est donc plus proche du formalisme ACCE-C que le simple ajout d'un module : les corrections sont entraînées à reproduire une cible résiduelle définie par les sorties mesurées de l'enseignant. À l'inférence, le modèle ACCE ne charge ni n'appelle l'enseignant SuperAttention.

## 4. ACCE-D

`ACCE_D` conserve un budget total de **quatre têtes** réparties `[1,1,1,1,0]` sur CHAR, ST, EMB, HME, META. META reçoit zéro tête dans cette variante et reste traité par les autres mécanismes ARCH. Avec `d_model=64`, chaque tête a exactement 16 canaux ; les largeurs Q/K/V sommées sur les branches valent exactement 64. ACCE-D n'instancie pas quatre MHA complètes de largeur 64 : elle projette une seule tête de largeur 16 par niveau actif, concatène les quatre têtes et applique une projection de sortie.

Cette allocation ramène le calcul attentionnel de 16 têtes cumulées dans la SuperAttention originale à 4 têtes au total. Les paramètres de toutes les autres composantes ARCH restent transférés et gelés pendant cette expérience.

## 5. Transfert et entraînement

- Point de départ : `artifacts/arch_model.pt` historique.
- Partage : tous les poids non attentionnels compatibles sont copiés à l'identique.
- ACCE-C : poids Q/K/V et output projection de la branche base (EMB ou ST) copiés depuis la branche SuperAttention correspondante ; normalisation copiée ; projections correctives initialisées à faible amplitude.
- ACCE-D : une tête par branche est initialisée depuis les poids SuperAttention du niveau correspondant ; la matrice de sortie est initialisée à partir des colonnes de sortie correspondantes.
- Tous les poids hérités ARCH sont gelés ; seuls les modules d'attention remplacés sont entraînés.
- 120 pas par variante, batch 12, séquence 64, AdamW, LR 3e-4, clipping 1.0, graine dérivée de 20261220.
- Perte : CE prochain caractère + 0,10 distillation agrégée ; ACCE-C ajoute 0,10 perte résiduelle par niveau + 0,10 perte résiduelle agrégée.
- Sélection par CE de validation à 30, 60, 90 et 120 pas. Aucun poids n'est sélectionné sur le holdout.
- Contrôle supplémentaire : SuperAttention fine-tuné pour 120 pas, uniquement ses poids attentionnels entraînables, avec la même CE et distillation vers la référence gelée.

## 6. Chemins d'inférence

```python
from arch import ARCHModel, DynamicCharTokenizer
# Construct with attention_mode='acce_c_emb', 'acce_c_st', or 'acce_d'.
# Load the corresponding best.pt strictly; see scripts/chat_acce.py.
```

Le constructeur ne crée pas `super_attention` dans les modèles ACCE. À l'inférence, le chemin de l'enseignant est absent du graphe actif.

## 7. Limites connues

- Il s'agit d'ARCH 1.0 (151k paramètres), pas d'ARCH 3.0.
- Le tokenizer est caractère Unicode, pas BPE et pas tokenizer de sous-mots généraliste.
- La fenêtre n'est que de 64 caractères.
- Le corpus est technique et petit.
- Les sorties prompt/réponse restent faibles et souvent incohérentes ; la baisse de CE ne prouve pas une amélioration conversationnelle.
- ACCE-C ajoute des projections/gates et reste plus lent sur ce contexte ; ACCE-D est plus rapide dans les répétitions CPU, mais perd légèrement en CE.
- Le holdout interne de 22 documents avait déjà été consulté dans la release ARCH 1.0 d'origine ; les résultats ici sont des diagnostics réutilisés, pas un nouveau test scellé.
