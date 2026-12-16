# Ingot Miner — État du projet et feuille de route

**Date : 16 décembre 2026**

**Dépôt :** https://github.com/0xRozier/Ingot

---

# 1. Objectif du projet

Développer un miner compétitif pour Ingot (Bittensor SN97).

L'objectif est de produire un modèle compact qui minimise la divergence :

`KL(teacher || miner)`

tout en respectant :
- Les limites mémoire de la compétition.
- Les contraintes de structure du modèle Genesis.
- La compatibilité avec le runtime utilisé par le validateur.
- Les exigences de validation et de soumission.

## Changement majeur de la compétition

Le 15 décembre 2026, l'équipe Ingot a annoncé l'abandon du format ternaire fixe PQ2_0.

La quantification est désormais libre, sous réserve de respecter le budget mémoire et de fonctionner avec le fork llama.cpp du validateur.

Nouvelle cible prioritaire :

| Paramètre | Valeur |
|---|---|
| Compétition | Affine 9B |
| Budget mémoire | 6 GB |
| Format | GGUF |
| Quantification | Libre |
| Runtime | Fork llama.cpp du validateur |
| Référence | Genesis / King Affine 9B |

L'ancienne compétition `qwen35_9b:q2` est désormais une cible historique.

Le travail effectué sur l'ancien modèle reste utile pour comprendre les mécanismes de quantification et de distillation, mais le développement compétitif doit maintenant se concentrer sur Affine 9B.

---

# 2. État expérimental historique

## Expérience 1 — Scale Optim + Greedy Codes

**Date : 10–11 décembre 2026**

Objectif : optimiser indépendamment les scales et les codes ternaires du Genesis.

Résultats :

| Métrique | Genesis | Challenger |
|---|---:|---:|
| KL | 0.07449 | 0.23178 |
| Reconstruction MSE | Baseline | Améliorée |

Environ 2,6 millions de codes ont été modifiés sur 62 millions.

Les vérifications suivantes ont été effectuées :
- Mapping correct des 201 tenseurs.
- Packing identity byte-identical.
- Reconstruction inverse vérifiée.
- Scales négatives négligeables.

**Conclusion :**

L'optimisation locale de chaque tenseur détruit les compensations d'erreurs entre couches apprises lors de l'entraînement initial de Genesis.

La MSE de reconstruction n'est donc pas un objectif suffisant pour améliorer la KL finale.

Cette approche ne doit pas être poursuivie comme stratégie principale.

## Expérience 2 — Layerwise Knowledge Distillation

**Date : 12 décembre 2026**

Objectif : optimiser les représentations intermédiaires par groupes de couches.

Résultats :

| Métrique | Genesis | Challenger |
|---|---:|---:|
| KL | 0.636 | 0.862 |

Dégradation d'environ 35 %.

Les couches 6–7 et 30–31 concentrent environ 90 % des modifications de codes.

Pourtant, l'amélioration de la MSE des hidden states ne se traduit pas par une amélioration de la KL end-to-end.

**Conclusion :**

La MSE intermédiaire ne constitue pas un substitut à la KL finale.

L'entraînement séquentiel des groupes de couches ne préserve pas nécessairement les compensations entre groupes.

Cette approche ne doit pas être utilisée seule comme stratégie d'optimisation.

---

# 3. Benchmark canonique et multi-domaines

**Date : 14–15 décembre 2026**

Un benchmark en PyTorch a été construit pour reproduire le protocole d'évaluation Ingot.

Fichier principal : `work/canonical_eval.py`

Fonctionnalités :
- Rendering avec le chat template officiel.
- Calcul de `KL(teacher || model)`.
- Agrégation par domaine.
- Budgets de réponse par domaine.
- Gestion des erreurs OOM.
- Chargement séquentiel des modèles.
- Chargement à la demande des logprobs du Teacher.
- Gestion des prompts longs avec KV cache.

La préparation du benchmark est réalisée par :

`work/prepare_benchmark.py`

Source des données :
- Dataset : `dendriteholdings/ingot_dataset`.
- Révision : `6b1c916f`.
- Split : `chungus`.
- Échantillonnage stratifié et déterministe SHA256.

## Validation multi-domaines v1

Première version utilisant une limite arbitraire de 8192 tokens.

Résultat :
- 78 samples évalués.
- 10 domaines couverts.
- SWE et Terminal absents.
- Genesis KL : 0.1028.

Cette version a été remplacée.

## Validation multi-domaines v2

La limite arbitraire de 8192 tokens a été remplacée par la logique officielle :

`MAX_MODEL_LEN (36864) - answer_budget(domain)`

Un forward en deux phases a également été ajouté pour les prompts longs :
1. Calcul du KV cache du prompt.
2. Calcul des logits des tokens de réponse.

Résultat :

| Métrique | Valeur |
|---|---:|
| Samples préparés | 120 |
| Samples évalués | 117 |
| Samples exclus | 3 |
| Domaines couverts | 12/12 |
| Genesis KL | 0.1256 |
| Self-eval Genesis/Genesis | 0.0000000000 |

### Résultats Genesis par domaine

| Domaine | KL/token | Samples |
|---|---:|---:|
| Math | 0.0376 | 11 |
| Date/time | 0.0661 | 6 |
| Competitive coding | 0.0675 | 3 |
| Reasoning | 0.0675 | 9 |
| Science hard | 0.0759 | 6 |
| Instruction following | 0.0815 | 12 |
| Long context | 0.1138 | 12 |
| Function calling | 0.1248 | 21 |
| Policy/tool use | 0.1408 | 13 |
| Knowledge | 0.2077 | 10 |
| SWE | 0.2498 | 5 |
| Terminal | 0.2772 | 9 |

### Limites connues

Le benchmark v2 utilise `--max-answer 512`.

Il est donc utilisable pour comparer les modèles dans ce protocole, mais ne reproduit pas nécessairement l'intégralité des budgets de réponse du validateur.

La KL de 0.1256 ne doit pas être comparée directement à la KL de 0.0565 obtenue avec `eval_smoke.py`.

Le self-eval nul valide la cohérence interne de la comparaison Genesis contre Genesis.

Il ne prouve pas à lui seul la conformité complète au validateur officiel.

---

# 4. Expérience 3 — End-to-End KL Training

**Date : 14 décembre 2026**

C'est l'expérience la plus importante du projet historique.

Objectif : minimiser directement la KL entre les logits du Teacher et ceux du Student.

Contrairement aux optimisations locales, le gradient traverse l'ensemble du modèle.

## Configuration

| Paramètre | Valeur |
|---|---|
| GPU | NVIDIA A6000 45 GB |
| Student | Genesis GGUF |
| Teacher | Qwen3.5-9B BF16 |
| Tenseurs entraînés | 32/201 |
| Couches full-attention | 8/32 |
| Paramètres latents | 469,8 millions |
| Optimizer | Adafactor |
| Learning rate latent | 0.01 |
| Learning rate scales | 1e-5 |
| Training samples | 468 |
| Held-out samples | 32 |
| Steps | 300 |
| Gradient accumulation | 4 |
| Max sequence | 2048 |

## Innovations techniques validées

Le pipeline single-GPU a nécessité plusieurs adaptations :

- Progressive GPU offload loader.
- Chargement progressif des embeddings et PrismLinear.
- Suppression de FSDP2.
- Frozen layers en mode exact.
- Mixed precision BF16.
- Adafactor pour réduire la consommation mémoire.
- Gradient checkpointing.
- Gradient accumulation.
- Resume depuis checkpoint.

Consommation mémoire :

| Élément | VRAM |
|---|---:|
| Student | 12,0 GB |
| Teacher | 17,9 GB |
| Total modèles | 29,9 GB |
| Peak avec activations | 38,8 GB |

## Résultats held-out

| Step | KL held-out |
|---|---:|
| 0 | 0.5953 |
| 20 | 0.4279 |
| 40 | 0.3267 |
| 60 | 0.3086 |
| 80 | 0.2998 |
| 100 | 0.2949 |
| 200 | 0.2928 |
| 300 | 0.29217 |

Amélioration held-out :

**-50,9 %**

Le resume depuis checkpoint a été validé avec reproduction du résultat au step 100.

La progression devient cependant très faible après le step 100.

## Première évaluation canonique

Le modèle entraîné a été packé en GGUF.

Le round-trip est vérifié avec zéro différence entre le delta et le GGUF packé.

Résultat sur 50 évaluations utilisant seulement quatre prompts builtin cyclés :

| Modèle | KL |
|---|---:|
| Genesis | 0.053752 |
| Challenger | 0.054647 |

Le challenger est 1,7 % moins bon.

Ce premier résultat était peu représentatif en raison du nombre insuffisant de prompts uniques.

## Réévaluation sur le benchmark multi-domaines v2

Le même challenger a ensuite été évalué sur les 117 samples et les 12 domaines.

Résultat :

| Modèle | KL globale |
|---|---:|
| Genesis | 0.1256 |
| Challenger Expérience 3 | 0.1229 |
| Gain relatif | **+2,1 %** |

Calcul :

`gain = (KL_genesis - KL_challenger) / KL_genesis`

### Résultats par domaine

| Domaine | Genesis | Challenger | Variation |
|---|---:|---:|---:|
| Terminal | 0.2772 | 0.2368 | -14,6 % |
| Math | 0.0376 | 0.0365 | -2,9 % |
| SWE | 0.2498 | 0.2437 | -2,4 % |
| Function calling | 0.1248 | 0.1222 | -2,1 % |
| Reasoning | 0.0675 | 0.0663 | -1,8 % |
| Knowledge | 0.2077 | 0.2063 | -0,7 % |
| Policy/tool use | 0.1408 | 0.1406 | -0,1 % |
| Science hard | 0.0759 | 0.0766 | +0,9 % |
| Competitive coding | 0.0675 | 0.0685 | +1,5 % |
| Instruction following | 0.0815 | 0.0827 | +1,5 % |
| Date/time | 0.0661 | 0.0679 | +2,7 % |
| Long context | 0.1138 | 0.1258 | +10,5 % |

### Diagnostic

Points positifs :
- Amélioration globale de 2,1 %.
- Gain important sur Terminal.
- Amélioration sur SWE.
- Amélioration sur plusieurs autres domaines.

Points négatifs :
- Régression de 10,5 % sur Long context.
- Régressions plus faibles sur quatre autres domaines.

Le gain sur Terminal, domaine non couvert par les données initiales d'entraînement, est intéressant.

Il pourrait indiquer une généralisation des modifications apprises.

La dégradation sur Long context pourrait être liée aux modifications des couches attention.

Ces explications restent des hypothèses.

### Conclusion de l'expérience 3

Le training end-to-end KL fonctionne techniquement et démontre une amélioration mesurable de la KL globale.

Cependant :
- Seulement 32 tenseurs sur 201 ont été entraînés.
- Les modifications restent très limitées.
- Le dataset d'entraînement n'était pas représentatif des 12 domaines.
- Le résultat de 2,1 % est inférieur à l'ancien seuil de victoire de 3 %.

C'est une preuve de potentiel, pas une victoire compétitive.

---

# 5. État réel des acquis techniques

Les éléments suivants ont été effectivement validés :

| Élément | État |
|---|---|
| Benchmark canonique | Fonctionnel |
| Benchmark multi-domaines v2 | Fonctionnel |
| Self-eval Genesis | Exactement nul |
| Calcul KL end-to-end | Fonctionnel |
| Progressive GPU offload loader | Fonctionnel |
| Training single-GPU | Fonctionnel |
| Adafactor | Fonctionnel |
| Gradient checkpointing | Fonctionnel |
| Resume checkpoint | Validé |
| Export GGUF | Validé |
| Round-trip packing | Zéro différence |
| Réévaluation challenger multi-domaines | Effectuée |
| Gain contre Genesis | +2,1 % sur l'ancien protocole |

Ces éléments constituent la base technique à préserver.

---

# 6. Travaux historiquement prévus mais non réalisés

La dernière section expérimentale de RESULTS.md propose encore plusieurs pistes pour l'ancien modèle ternaire.

Elles ne doivent pas être considérées comme terminées.

## A. Entraîner toutes les couches

L'expérience actuelle n'entraîne que 32 tenseurs.

La prochaine configuration envisagée était :

`--train attention`

Cette configuration permettrait d'entraîner les 201 PrismLinear tenseurs au lieu de 32.

Estimation initiale :
- Besoin mémoire : 60–70 GB VRAM.
- GPU envisagé : A100 80 GB.
- Alternative : gradient checkpointing agressif et optimizer CPU offload.

Aucun résultat d'entraînement complet sur les 201 tenseurs n'est documenté dans RESULTS.md.

## B. Diversifier les données

Remplacer le dataset initial de 468 samples mono-domaine par un dataset multi-domaines.

Objectif :
- Couvrir les 12 domaines.
- Utiliser des exemples de prompts longs.
- Conserver un holdout indépendant.
- Réduire les régressions par domaine.

## C. Augmenter les steps

Le training actuel est en plateau après environ 100 steps.

L'augmentation du nombre de tenseurs entraînés pourrait changer cette dynamique.

Mais davantage de steps ne doivent être testés qu'après amélioration de la couverture et de la diversité des données.

## D. Évaluation réaliste

Poursuivre les évaluations avec les vrais samples du validateur plutôt qu'avec les quatre prompts builtin.

Cette étape est déjà partiellement accomplie grâce au benchmark v2.

Il reste à améliorer la représentativité et à reproduire le protocole officiel complet.

---

# 7. Nouvelle stratégie : Affine 9B

L'annonce de l'équipe Ingot modifie la priorité du projet.

L'objectif n'est plus de modifier les codes ternaires du Genesis historique.

Il faut maintenant rechercher la meilleure quantification possible sous la limite mémoire de 6 GB.

## Objectif mathématique

Minimiser :

`KL(teacher || miner)`

Sous les contraintes :

`memory(model) <= 6 GB`

et :

- Structure GGUF conforme.
- Métadonnées conformes.
- Tenseurs compatibles.
- Fonctionnement sur le fork llama.cpp du validateur.

## Ce qui peut être réutilisé

| Composant | Réutilisation |
|---|---|
| Benchmark multi-domaines | Forte |
| Calcul KL | Forte, après adaptation |
| Préparation des datasets | Forte |
| Cache Teacher | À reconstruire pour le nouveau Teacher |
| Pipeline single-GPU | Base réutilisable |
| Progressive loader | À adapter |
| Adafactor | Réutilisable |
| Gradient checkpointing | Réutilisable |
| Training latent ternaire | Spécifique à l'ancien format |
| Export PQ2_0 | À remplacer |
| Validation GGUF | À adapter au nouveau Genesis |

Il faut impérativement identifier le nouveau Teacher et le nouveau Genesis avant de réutiliser les anciens caches ou résultats.

---

# 8. Feuille de route Affine 9B

## P0 — Spécifications officielles

Avant toute expérience coûteuse :

- [ ] Récupérer le dernier commit du dépôt Ingot.
- [ ] Lire le dernier `llms.txt`.
- [ ] Identifier le Teacher Affine 9B exact.
- [ ] Identifier le Genesis Affine 9B exact.
- [ ] Identifier le King actuel.
- [ ] Récupérer le commit exact du fork llama.cpp.
- [ ] Vérifier les formats de quantification acceptés.
- [ ] Vérifier la limite mémoire exacte.
- [ ] Vérifier les contraintes de structure et de métadonnées.
- [ ] Vérifier les budgets de réponse et l'agrégation KL.
- [ ] Vérifier les modalités de changement de version du Teacher.

Livrable : `AFFINE_SPEC.md`.

## P1 — Nouveau benchmark

Adapter le benchmark existant au Teacher Affine.

- [ ] Charger le Teacher.
- [ ] Charger le Genesis.
- [ ] Vérifier le tokenizer.
- [ ] Vérifier le chat template.
- [ ] Vérifier les budgets par domaine.
- [ ] Adapter le traitement des prompts longs.
- [ ] Reproduire le self-eval Genesis.
- [ ] Mesurer la KL par domaine.
- [ ] Enregistrer les tokens et samples évalués.
- [ ] Construire un benchmark de validation indépendant.
- [ ] Préparer une évaluation locale complète.

Livrable : baseline Affine reproductible.

## P2 — Baselines de quantification

Construire plusieurs candidats sous 6 GB.

Premiers tests :

| Candidat | Approche |
|---|---|
| A | Genesis Affine original |
| B | Quantification uniforme Q3 |
| C | Quantification uniforme Q4 |
| D | Quantification uniforme Q5 si possible |
| E | Quantification mixte Q3/Q4 |
| F | Quantification mixte Q3/Q4/Q5 |

Les formats doivent être vérifiés sur le fork llama.cpp officiel.

Pour chaque candidat, mesurer :
- Taille des tenseurs.
- Taille du GGUF.
- KL globale.
- KL par domaine.
- Temps d'inférence.
- Consommation mémoire.
- Compatibilité runtime.

Livrable : tableau comparatif qualité/taille.

## P3 — Quantification mixte

Piste de recherche prioritaire.

Hypothèse : certains tenseurs nécessitent davantage de précision que d'autres pour conserver les distributions du Teacher.

Actions :
- [ ] Mesurer la sensibilité de chaque tenseur.
- [ ] Effectuer des ablations par couche.
- [ ] Tester différents formats par groupe de couches.
- [ ] Comparer embeddings et normes.
- [ ] Étudier séparément attention et MLP.
- [ ] Optimiser l'allocation du budget mémoire.
- [ ] Vérifier les interactions entre quantifications.

Ne pas supposer que la sensibilité d'un tenseur isolé prédit exactement son impact dans le modèle complet.

Livrable : allocation du budget mémoire optimisée.

## P4 — Distillation end-to-end

Réutiliser le pipeline de l'expérience 3.

L'adapter aux paramètres de quantification affine.

Expériences :
- [ ] Optimisation des scales.
- [ ] Calibration des paramètres de quantification.
- [ ] STE adapté au format.
- [ ] Entraînement multi-domaines.
- [ ] Comparaison de learning rates.
- [ ] Comparaison des stratégies d'optimisation.
- [ ] Holdout indépendant.
- [ ] Sélection des checkpoints sur la KL de validation.
- [ ] Export GGUF régulier.

Objectif : minimiser directement la KL finale, et non uniquement la MSE de reconstruction.

## P5 — Qualité par domaine

La régression Long context de l'expérience 3 constitue un enseignement important.

Actions :
- [ ] Ajouter des prompts longs.
- [ ] Tester des contextes de différentes tailles.
- [ ] Mesurer séparément la KL Long context.
- [ ] Tester l'impact des couches attention.
- [ ] Vérifier les budgets de réponse.
- [ ] Éviter les régressions importantes dans les autres domaines.

Objectif : optimiser la KL globale sans dégrader excessivement certains domaines.

## P6 — Compatibilité runtime

Étape obligatoire.

- [ ] Compiler le fork llama.cpp au commit exact.
- [ ] Charger le GGUF final.
- [ ] Vérifier les métadonnées.
- [ ] Vérifier tous les tenseurs.
- [ ] Vérifier les types de quantification.
- [ ] Tester les générations.
- [ ] Tester les longues séquences.
- [ ] Mesurer la mémoire réelle.
- [ ] Vérifier le résultat de `ingot check-model`.

Ne jamais considérer un modèle comme prêt à soumettre uniquement parce qu'il fonctionne dans Transformers.

## P7 — Soumission

Avant toute soumission :

- [ ] Vérifier le Teacher actif.
- [ ] Vérifier le King actuel.
- [ ] Évaluer le modèle sur le benchmark complet.
- [ ] Vérifier la marge de victoire officielle.
- [ ] Vérifier la taille mémoire.
- [ ] Vérifier le GGUF.
- [ ] Vérifier le runtime.
- [ ] Vérifier le hash.
- [ ] Vérifier la hotkey.
- [ ] Vérifier le coût d'enregistrement.
- [ ] Archiver les résultats.

Une hotkey doit être considérée comme une tentative compétitive précieuse.

Tous les tests doivent être effectués localement avant la soumission.

---

# 9. Reproductibilité

Chaque expérience doit disposer d'un manifeste contenant :

- Commit du dépôt Ingot.
- Commit du fork llama.cpp.
- Identifiant du Teacher.
- Identifiant du Genesis.
- Identifiant du King.
- Hash du dataset.
- Hash des samples.
- Tokenizer.
- Chat template.
- Budgets de réponse.
- Paramètres d'évaluation.
- Formats de quantification.
- Hash du GGUF.
- Taille des tenseurs.
- KL globale.
- KL par domaine.
- Nombre de samples et de tokens.

Les caches de logprobs doivent être invalidés à chaque changement de Teacher, tokenizer, template, dataset ou configuration d'évaluation.

Ne jamais comparer directement des KL calculées avec des Teachers ou des protocoles différents.

---

# 10. Tableau de suivi

| Priorité | Travail | Statut |
|---|---|---|
| Historique | Expérience Scale Optim + Greedy | Terminée, échec |
| Historique | Layerwise KD | Terminée, échec |
| Historique | Benchmark multi-domaines v2 | Terminé |
| Historique | Self-eval Genesis | Validé |
| Historique | Training end-to-end 32 tenseurs | Terminé |
| Historique | Réévaluation multi-domaines | Terminée, +2,1 % |
| Ancien modèle | Training 201 tenseurs | Non réalisé |
| Ancien modèle | Dataset multi-domaines complet | Non réalisé |
| Affine P0 | Spécifications officielles | À vérifier |
| Affine P1 | Benchmark Teacher/Genesis | À faire |
| Affine P2 | Baselines uniformes | À faire |
| Affine P3 | Quantification mixte | À faire |
| Affine P4 | Distillation end-to-end | À faire |
| Affine P5 | Optimisation par domaine | À faire |
| Affine P6 | Validation llama.cpp | À faire |
| Affine P7 | Évaluation et soumission | À faire |

---

# 11. Décision stratégique

La principale réussite technique du projet est la validation d'un pipeline end-to-end capable d'améliorer la KL d'un modèle quantifié.

Le gain de 2,1 % sur le benchmark multi-domaines est encourageant, mais il concerne l'ancien modèle ternaire et ne garantit rien sur la nouvelle compétition.

Il serait risqué de continuer à investir massivement dans l'ancien modèle alors que la compétition a changé de format.

La priorité est désormais :

1. Comprendre précisément les spécifications Affine 9B.
2. Reproduire le benchmark sur le nouveau Teacher.
3. Établir des baselines de quantification.
4. Identifier les tenseurs sensibles.
5. Optimiser l'allocation du budget de 6 GB.
6. Adapter la distillation end-to-end.
7. Valider le GGUF dans le runtime officiel.
8. Soumettre uniquement après une évaluation robuste.

## Objectif final

Construire le meilleur modèle Affine 9B possible sous 6 GB, avec une KL inférieure à celle du King, une compatibilité complète avec le validateur Ingot et un gain reproductible sur les différents domaines.

**L'avantage compétitif recherché repose sur trois éléments : quantification mixte intelligente, optimisation directe de la KL et validation rigoureuse.**
