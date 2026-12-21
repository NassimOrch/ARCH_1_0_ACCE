# Rapport expérimental — ACCE sur ARCH 1.0

**Version :** ARCH 1.0 + ACCE research build  
**Date :** 20 décembre 2026  
**Matériel :** CPU, 2 threads, PyTorch 2.10.0+cpu  
**Statut :** trois variantes ACCE intégrées et entraînées ; 120 générations prompt/réponse enregistrées ; résultat non concluant en qualité, gain de latence modeste pour ACCE-D.

## 1. Périmètre réel

L'archive `ARCH_3_0_RELEASE.zip` n'était pas accessible dans l'espace de travail système après recherche globale. Conformément à la règle de repli, le modèle effectivement modifié est **ARCH 1.0** extrait de `source_arch.rar`. Ce rapport ne décrit pas une modification d'ARCH 3.0.

Le checkpoint source d'ARCH 1.0 comporte 151 182 paramètres appris, 154 caractères de vocabulaire, une fenêtre de 64 caractères, 125 documents d'entraînement et 33 de validation. Le holdout interne contient 22 documents et avait déjà été évalué dans la release originale ; son utilisation ici est donc diagnostique et réutilisée, non un test nouvellement scellé.

## 2. Variantes comparées

1. `super_attention` : checkpoint historique original, aucune mise à jour supplémentaire.
2. `super_finetuned` : contrôle d'adaptation, 120 mises à jour où seuls les paramètres SuperAttention sont entraînables.
3. `acce_c_emb` : une MHA dense sur EMB, quatre champs correctifs causaux provenant de CHAR/ST/HME/META.
4. `acce_c_st` : une MHA dense sur ST, corrections provenant de CHAR/EMB/HME/META.
5. `acce_d` : quatre têtes globales distribuées `[1,1,1,1,0]` entre CHAR/ST/EMB/HME ; META est exclu du budget attentionnel ACCE-D, mais reste actif dans les autres mécanismes ARCH.

Dans les trois variantes ACCE, l'ancien SuperAttention n'est pas instancié dans le modèle d'inférence. Il sert d'enseignant gelé uniquement au moment du fine-tuning.

## 3. Entraînement et transfert

Pour chaque variante : 120 mises à jour, batch 12, longueur 64, AdamW, learning rate 3e-4, clipping de gradient 1.0. Les poids hérités hors attention sont copiés depuis le checkpoint historique et gelés. Seul le nouveau module d'attention est entraîné.

ACCE-C utilise une distillation agrégée de la sortie enseignant ainsi que des cibles résiduelles par niveau calculées à partir des sorties brutes des branches SuperAttention :

\[
R_{\ell,t}=w_{\ell,t}(A_{\ell,t}-A_{b,t})+s_{\ell,t}(\sum_{j<4}w_{j,t}-1)A_{b,t}.
\]

Les poids \(s_{\ell,t}\) répartissent le terme de masse résiduelle entre les branches auxiliaires enseignées. META n'a pas de branche SuperAttention historique et reçoit une cible résiduelle directe nulle, mais sa correction reste soumise à la perte du prochain caractère et à la distillation agrégée. Une Huber loss par niveau et une Huber loss globale supervisent les corrections. Une troisième Huber loss calibre explicitement chaque gate à la magnitude relative bornée du résidu enseignant : $c_{\ell,t}=\operatorname{clip}_{[0,1]}(\|R_{\ell,t}\|/(\|A_{b,t}^T\|+\epsilon))$. Le coefficient de calibration vaut 0,10.

ACCE-D utilise la distillation de la sortie attentionnelle agrégée et la cross-entropy du prochain caractère. `super_finetuned` constitue un contrôle entraîné au même budget de 120 pas, uniquement sur les paramètres SuperAttention.

## 4. Évaluation commune

Tous les modèles ont été évalués sur **exactement les mêmes 64 lots déterministes** de validation et les mêmes 64 lots diagnostiques du holdout interne, soit 49 152 caractères cibles par partition et par modèle. Aucun checkpoint n'a été sélectionné sur le holdout. La sélection des variantes a été effectuée sur la validation.

| Modèle | Paramètres | CE validation | PPL validation | CE holdout réutilisé | PPL holdout | Forward médian (ms) |
|---|---:|---:|---:|---:|---:|---:|
| SuperAttention original | 151 182 | 2,59706 | 13,4242 | 2,67130 | 14,4587 | 3,630 |
| SuperAttention fine-tuné | 151 182 | **2,59123** | **13,3462** | **2,66532** | **14,3725** | 3,810 |
| ACCE-C-EMB | 145 110 | 2,61352 | 13,6470 | 2,68958 | 14,7255 | 5,741 |
| ACCE-C-ST | 145 110 | 2,59602 | 13,4102 | 2,66962 | 14,4345 | 4,312 |
| ACCE-D | 102 030 | 2,60973 | 13,5954 | 2,68301 | 14,6291 | **2,961** |

Latence : batch 1, longueur 64, CPU 2 threads ; trois répétitions indépendantes, chacune avec 8 échauffements puis 40 mesures. Les valeurs du tableau sont les médianes des trois médianes par modèle, et les temps incluent le forward ARCH entier, pas uniquement le noyau d'attention. Les plages des trois médianes sont consignées dans `reports/acce_latency_repeats.json`.

## 5. Lecture des résultats

- ACCE-D est environ **18,4 % plus rapide** que SuperAttention original au forward complet, et environ 22,3 % plus rapide que le contrôle SuperAttention fine-tuné, selon les médianes des répétitions. Son nombre de paramètres est inférieur de 32,5 % au modèle historique. En contrepartie, sa CE validation est moins bonne de 0,01267 nats/caractère que SuperAttention original et moins bonne de 0,01850 que le contrôle fine-tuné.
- ACCE-C-EMB est plus lent que SuperAttention original d'environ 58,2 % sur le forward complet et sa CE est moins bonne de 0,01647.
- ACCE-C-ST est presque à égalité avec SuperAttention original sur la validation (écart de -0,00104) et sur le holdout réutilisé (écart de -0,00168), mais son forward est environ 18,8 % plus lent. Il ne dépasse pas le contrôle SuperAttention fine-tuné en CE.
- Le contrôle SuperAttention fine-tuné est le meilleur en CE de cette expérience. Il montre qu'une partie des variations vient du fine-tuning et non nécessairement de la nouvelle architecture.

Ces écarts sont faibles et une seule graine a été utilisée. Il n'est pas justifié de conclure à une supériorité statistique d'une variante. ACCE-D offre un compromis vitesse/paramètres intéressant, mais la légère dégradation de CE doit rester visible.

## 6. Générations prompt/réponse réelles

Une suite de 12 prompts français/anglais a été exécutée sur cinq modèles et deux modes de décodage :

- greedy (argmax) ;
- sampling (température 0,85, top-k 24, graine 987654321).

Chaque continuation est limitée à 72 caractères. **120 sorties réelles** sont conservées, avec prompt, réponse exacte, identifiants générés, latence, débit et SHA-256 du checkpoint. Fichiers :

- `reports/acce_prompt_responses.jsonl` — journal complet machine-readable ;
- `reports/acce_prompt_responses.txt` — transcription lisible ;
- `reports/acce_prompt_responses.csv` — tableau ;
- `reports/prompt_responses/{greedy,sample}/` — JSON individuels par prompt et modèle.

Les sorties restent généralement fragmentaires et répétitives. ACCE-D est la variante la plus rapide en génération (environ 0,226 s en greedy et 0,229 s en sampling par réponse de 72 caractères dans cette mesure), tandis que les deux variantes ACCE-C sont plus lentes. Aucun modèle ne peut être décrit comme assistant conversationnel fonctionnel à partir de ces sorties.

## 7. Tests et vérifications

- 17 tests passent : 8 tests historiques ARCH 1.0, 8 tests d'intégration ACCE et 1 test de chargement strict des checkpoints.
- Forward et backward vérifiés pour ACCE-C-EMB, ACCE-C-ST et ACCE-D.
- Tests de causalité par perturbation du suffixe futur.
- Vérification qu'ACCE-C contient exactement une MHA dense.
- Vérification que le budget ACCE-D totalise 4 têtes et 64 canaux Q/K/V, pas quatre projections pleine largeur.
- Test de parité : `SuperAttention.forward` et `forward_with_level_outputs()[0]` donnent les mêmes sorties.
- Chargement strict des cinq checkpoints finaux.
- Journal de prompts : 120/120 enregistrements et hashes vérifiés.

## 8. Limites

1. Le résultat porte sur ARCH 1.0, pas ARCH 3.0.
2. Le modèle est de 151k paramètres et caractère-par-caractère ; ce n'est pas un LLM de 125M paramètres.
3. Le corpus est petit et spécialisé.
4. Le holdout interne est réutilisé, non scellé neuf.
5. Une graine seulement, pas d'intervalle de confiance ni de réplications indépendantes.
6. Les réponses générées restent peu intelligibles ; la meilleure CE n'implique pas une capacité de dialogue.
7. Les latences sont CPU, batch 1 et contexte court ; elles varient avec le matériel.

## Conclusion

ACCE est désormais branché dans le graphe réel d'ARCH 1.0 : ACCE-C utilise une seule attention dense et quatre champs correctifs causaux ; ACCE-D répartit un budget global de quatre têtes entre les niveaux. Les deux variantes ont été entraînées et testées. Dans cette expérience, ACCE-D réduit modestement le temps de calcul et le nombre de paramètres mais dégrade légèrement la CE ; ACCE-C-ST conserve presque la CE de SuperAttention mais est plus lent. **Le résultat est expérimental et nuancé, pas une validation définitive d'ACCE ni une modification d'ARCH 3.0.**
