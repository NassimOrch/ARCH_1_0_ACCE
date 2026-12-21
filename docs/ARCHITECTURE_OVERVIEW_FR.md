# Architecture logicielle — ARCH 1.0 / 2.0 (référence de recherche)

## Pipeline

```text
Texte Unicode
  -> DynamicCharTokenizer (sans BPE)
  -> DToken : char | st | emb | HME | meta
  -> dTokSpace : codebooks + affectation sparse top-k
  -> HLCTC-S : choix/poids des niveaux actifs
       |-> Super Attention : Q/K/V causaux par char/st/emb/HME
       |-> DperD : sélection de blocs latents
       |-> Attention-Revers : géométrie locale des cordes
  -> CCM : attraction + résonance récurrente + tension + compétition
  -> CRC : agrégation du champ de résonance
  -> MPS-ADN : projections quantifiées + reconstruction
  -> raffinement HME
  -> normalisation + décodeur de caractère
  -> génération autoregressive
```

## Correspondance des niveaux DToken

Pour chaque position temporelle, le tenseur construit cinq représentations causales :

- `char` : embedding du caractère Unicode.
- `st` : convolution à trois caractères, avec padding uniquement à gauche ; un futur caractère ne peut pas influencer la position courante.
- `emb` : moyenne du préfixe du mot courant jusqu'à cette position.
- `HME` : moyenne du contexte causal borné.
- `meta` : caractéristiques orthographiques (codepoint normalisé, alphabet, chiffre, espace, majuscule, ponctuation).

Le tenseur empilé a la forme `[batch, temps, 5 niveaux, dimension]`.

## dTokSpace

Pour chaque niveau, `dTokSpace` contient un dictionnaire de prototypes entraînables. Une projection requête est comparée aux prototypes normalisés, les `top-k` valeurs sont sélectionnées et combinées par softmax. Le vecteur prototype aligne la représentation du niveau ; les termes de commitment/codebook constituent une perte auxiliaire. Cela réalise une banque de représentations dynamique apprise ; ce n'est pas encore un dictionnaire persistant éditable à chaud en production.

## HLCTC et DperD

`HLCTC-S` produit une distribution contextuelle sur les niveaux actifs. En phase de stabilisation 1, seuls char/st sont autorisés ; en phase 2/3, sélection top-4. `DperD` partitionne la dimension cachée en quatre blocs et fait une sélection top-2, avec pondération apprise.

## Super Attention et Attention-Revers

Les deux mécanismes sont présents dans le pipeline :
- `SuperAttention` a des projections Q/K/V indépendantes pour char, st, emb et HME, avec masque triangulaire causal et pondération HLCTC.
- `AttentionReverse` calcule les champs de position, orientation, tension, couleur et chaleur. La force locale est `tau_j * exp(-d_colour) / (d_C² + eps)` et la normalisation est locale, sur les seules positions précédentes.

La première branche suit l'opérateur multi-échelle défini dans Arch 1.0 ; la seconde est une approximation computationnelle locale des relations de cordes décrites dans Arch 2.0. Leur coexistence est coûteuse et ne prouve pas une accélération face à un Transformer.

## CCM / CRC

La corde possède un terme d'attraction `a`, une résonance `r`, une tension `tau` et une énergie. La résonance suit `r_t = gamma r_(t-1) + phi_t` ; le code utilise sa forme fermée exacte. Une compétition softmax pondère les cinq niveaux, puis le résultat pré-aligné et le CRC sont agrégés.

## MPS-ADN et sécurité

MPS-ADN transforme l'état latent en quatre vues de code quantifiées puis reconstruites. NUCLEUS-6 est un ensemble de garde-fous locaux : filtrage syntaxique d'entrée, normalisation prudente, vérification de tenseurs finis, cache LRU borné, empreinte SHA-256 et journal chaîné. Ce n'est ni une certification de sûreté ni un système de consensus distribué.

## Invariants testés

Les tests vérifient le round-trip tokenizer, l'absence de fuite du futur dans DToken, Attention-Revers et Super Attention, les formes de tenseurs, la stabilité numérique, la récurrence CCM, un passage avant/arrière complet et le garde-fou NUCLEUS-6.
