# Rapport d'expérience ARCH — entraînement et génération

Date d'exécution : 18 décembre 2026. Plateforme d'exécution : CPU seulement, PyTorch 2.10.0+cpu.

## Objectif

Construire une référence logicielle testable à partir des mécanismes centraux d'`Arch_1_0.tex` et d'`Arch_2_0.tex`, apprendre un modèle causal de caractères sur les sources fournies et mesurer validation, holdout interne et génération. Ce rapport n'assimile pas la réalisation logicielle à la validation des hypothèses théoriques.

## Corpus et séparation des données

L'archive `SondeOps_model_0.zip` contient 147 documents TRAIN et 33 VALIDATION selon l'audit et les JSONL fournis. Un jeu OOD de 76 documents est mentionné par l'audit, mais le fichier correspondant n'existe pas dans l'archive extraite ni dans les archives complètes examinées. Aucun score OOD n'est donc rapporté.

Avant le premier entraînement, 22 documents complets ont été retirés des 147 documents TRAIN comme `holdout_internal`; 125 sont restés dans `train.jsonl`. Les 33 documents VALIDATION source ont été conservés pour la sélection du checkpoint. Les SHA-256 source sont consignés dans `data/splits.json`. Il n'y a pas de chevauchement des SHA entre fit, holdout et validation.

Les autres jeux sous `dataset/` n'ont pas été mélangés à la langue générale : le lot batch est majoritairement répétitif, contient une ligne JSON invalide, et l'échantillon Screenplay consulté révèle de fortes répétitions et seulement un petit nombre de contenus conversationnels distincts. Les jeux auxiliaires nécessiteraient un audit, un dédoublonnage, un examen des licences et une tâche spécifique.

## Configuration

- Tokenizer : Unicode caractère par caractère, sans BPE.
- Dimension cachée : 64.
- Fenêtre de contexte : 64 caractères.
- dTokSpace : 16 prototypes par niveau, top-3.
- Super Attention : 4 têtes, 4 niveaux (char/st/emb/HME), masque causal.
- Attention-Revers : fenêtre locale de 8 positions précédentes.
- DperD : 4 blocs, top-2.
- MPS-ADN : 4 vues, code dimension 8, codebook de 32 entrées.
- Batch : 16 séquences.
- Optimiseur : AdamW, taux 3e-4, weight decay .01, clipping gradient 1.0.
- Curriculum : 200 mises à jour en phase 1 (char/st), 200 en phase 2 (hiérarchie complète), 200 en phase 3 (continuation du modèle complet). La phase 3 réutilise la même perte composite ; ce n'est pas un objectif de calibration CRC séparé.
- Paramètres entraînables : 151 182.
- Entraînement total : 600 mises à jour.

## Résultats mesurés

| Mesure | Résultat |
|---|---:|
| Meilleure cross-entropy validation (à checkpoint selection) | 2.557749 |
| Validation finale, 24 mini-lots | 2.619387 |
| Holdout interne, 64 mini-lots de 16 × 64 | 2.668962 |
| Perplexité holdout (`exp(CE)`) | 14.424995 |
| Nombre de générations sauvegardées | 66 |
| Cibles de génération par cas | 128 caractères |
| Caractères générés en groupe | 8 448 |
| Débit génération groupée CPU | 566.83 caractères/s |

Le checkpoint utilisé pour l'évaluation est celui ayant la meilleure valeur de validation enregistrée à la phase 3. Le holdout interne a été utilisé après gel du modèle, une fois, pour l'évaluation rapportée. Il n'a pas été utilisé pour le choix des hyperparamètres.

## Qualité des générations

Les sorties ont été examinées et restent souvent peu cohérentes (fragments de mots, chaînes lexicalement déformées, phrases non fiables). Une cross-entropy plus faible montre que le modèle apprend des régularités statistiques du corpus ; elle ne signifie pas qu'il sait répondre correctement à une question. Les 66 cas complets (prompt, continuation de référence, génération) sont fournis dans `generation_review.txt` et `generation_review.jsonl`.

L'interface de chat est donc un banc d'essai reproductible et un outil d'inspection des comportements, pas un assistant utilisable en production.

## Intégrité scientifique et limites

- Entraînement à partir de zéro ; aucun checkpoint préentraîné de 269 Mo n'a été utilisé.
- Aucun dataset OOD absent n'a été reconstruit ou simulé.
- Aucun benchmark comparatif Transformer n'a été exécuté.
- Le débit de 566,83 caractères/s est mesuré en batch sur ce CPU ; aucun gain relatif ou accélération n'est affirmé.
- Les mécanismes VPU matériel, KAN/RAG/LoRA, distillation multi-modèle, fusion topologique complète, plasticité en ligne complète, PKI/quorum distribué et sandbox multi-agent ne sont pas livrés.
- Les affirmations d'AGI, de supériorité, de baisse de latence ou d'usage robotique demeurent non testées.

## Reproduction

Depuis la racine du projet :

```bash
python scripts/train.py --steps 200 --batch-size 16 --seq-len 64 --d-model 64
python -m pytest -q tests
python scripts/evaluate_holdout.py
python scripts/verify_release.py
```

Attention : `train.py` réentraîne depuis zéro et écrase les checkpoints. L'évaluation réécrit les fichiers de holdout ; ne pas l'utiliser comme boucle d'optimisation. Les résultats livrés sont ceux des fichiers de rapport inclus dans l'archive.
