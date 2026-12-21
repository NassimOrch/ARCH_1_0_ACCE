# Notes de livraison / Release notes — ARCH 1.0 + ACCE

## Français

- Repli appliqué sur ARCH 1.0 car `ARCH_3_0_RELEASE.zip` était absent de l'espace système consultable.
- Le checkpoint historique ARCH 1.0 est inclus sans modification ; son SHA-256 est vérifié par `scripts/verify_release.py`.
- Trois variantes intégrées : ACCE-C-EMB, ACCE-C-ST et ACCE-D ; plus SuperAttention original et SuperAttention fine-tuné pour comparaison.
- Les modules ACCE-C utilisent une seule MHA dense et des corrections linéaires causales ; ACCE-D répartit réellement les têtes et les canaux Q/K/V.
- Les corrections ACCE-C sont entraînées sur des résidus par niveau et sur un résidu global de l'enseignant SuperAttention. L'enseignant n'est pas utilisé en inférence.
- Les cinq checkpoints ont été chargés strictement et comparés sur des lots identiques de validation/holdout diagnostique.
- 120 sorties prompt/réponse réelles, avec les identifiants générés et les hashes des checkpoints, sont incluses.
- La qualité conversationnelle reste faible. ACCE-D est légèrement plus rapide, avec une petite dégradation de CE ; ACCE-C-ST conserve une CE proche du modèle d'origine mais coûte davantage en temps.
- Après extraction : `python scripts/verify_release.py` effectue les contrôles de manifeste, de données, de checkpoints, de prompts/réponses, de CRC ZIP et les tests unitaires.

## English

- ARCH 1.0 fallback was used because `ARCH_3_0_RELEASE.zip` was absent from the accessible system workspace.
- The historical ARCH 1.0 checkpoint is included unchanged; its SHA-256 is checked by `scripts/verify_release.py`.
- Three integrated variants: ACCE-C-EMB, ACCE-C-ST and ACCE-D; original and fine-tuned SuperAttention are also included for comparison.
- ACCE-C uses one dense MHA plus causal linear corrections; ACCE-D distributes both heads and Q/K/V channels correctly.
- ACCE-C corrections are trained against per-level residuals and a global residual from the SuperAttention teacher. The teacher is not used at inference.
- All five checkpoints were strictly loaded and compared on identical validation/reused-diagnostic-holdout batches.
- 120 actual prompt/response outputs, including generated IDs and checkpoint hashes, are included.
- Conversational quality remains weak. ACCE-D is slightly faster with a small CE degradation; ACCE-C-ST nearly preserves original CE but adds latency.
- After extraction, `python scripts/verify_release.py` checks manifests, data, checkpoints, prompt/response logs, ZIP CRCs and unit tests.
