# GPT.md — Analyse technique et feuille de route Ingot SN97

**Dernière mise à jour : 15 décembre 2026**  
**Projet :** Ingot — Bittensor Subnet 97  
**Dépôt :** https://github.com/0xRozier/Ingot

---

# 1. Synthèse exécutive

Le projet Ingot a franchi plusieurs étapes importantes.

L'infrastructure permet désormais :
- De charger un modèle 9B quantifié avec une mémoire GPU limitée.
- D'entraîner le modèle end-to-end sur une seule A6000 de 45 Go.
- De reprendre un entraînement depuis un checkpoint.
- D'exporter les paramètres optimisés au format GGUF PQ2_0.
- De vérifier l'intégrité du modèle exporté.
- D'évaluer les performances avec une métrique KL.
- De construire un benchmark multi-domaines à partir du véritable dataset Ingot.

La nouveauté majeure est la mise en place d'un benchmark déterministe de 120 samples répartis sur 12 domaines, accompagné d'un holdout de 30 samples.

Une première baseline Genesis a été mesurée :

| Indicateur | Résultat |
|---|---:|
| Samples préparés | 120 |
| Samples effectivement évalués | 78 |
| Domaines représentés | 10 / 12 |
| Genesis KL | **0,1028** |
| Self-eval Genesis vs Genesis | **0,0000** |

Cette baseline constitue une avancée importante par rapport aux précédentes évaluations reposant sur quelques prompts artificiels.

Cependant, 42 samples sont encore exclus, principalement à cause de leur longueur. Deux domaines, SWE et Terminal, ne sont pas représentés dans les résultats.

La priorité immédiate n'est donc plus de développer une nouvelle méthode d'entraînement, mais de consolider le benchmark et de réévaluer les anciens modèles avec ce nouveau protocole.

**Décision principale : terminer le benchmark, réévaluer le challenger de l'expérience 3, puis seulement lancer un entraînement couvrant davantage de tenseurs.**

---

# 2. Objectif technique

L'objectif du miner est de battre le modèle Genesis/King du subnet Bittensor Ingot (SN97), en produisant un modèle quantifié au format GGUF PQ2_0.

## Configuration de référence

| Élément | Valeur |
|---|---|
| Modèle cible | `qwen35_9b:q2` |
| Teacher | `Qwen/Qwen3.5-9B` BF16 |
| Modèle de départ | Genesis GGUF `Ingot-genesis-9B-Q2` |
| Format | GGUF PQ2_0 |
| Codes quantifiés | {-1, 0, +1} |
| Scales | FP16 |
| Groupes de quantification | 128 poids |
| Métrique | KL(teacher \|\| miner) |
| Objectif annoncé | Au moins 3 % meilleur que le King |
| Marge interne visée | 8 % |

Le gain relatif est calculé ainsi :

`gain = (KL_genesis - KL_candidat) / KL_genesis`

Un gain positif signifie que le candidat est meilleur que Genesis.

Toutes les comparaisons doivent utiliser exactement :
- Les mêmes samples.
- Le même Teacher.
- Les mêmes paramètres d'évaluation.
- Les mêmes budgets de réponse.
- Le même code d'évaluation.
- Les mêmes règles d'agrégation.

---

# 3. Historique des expérimentations

## Expérience 1 — Scale Optim + Greedy Codes

**Résultat : échec malgré une amélioration de la reconstruction locale.**

Résultats rapportés :

| Indicateur | Résultat |
|---|---:|
| Genesis KL | 0,07449 |
| Challenger KL | 0,23178 |
| Codes modifiés | Environ 2,6 millions |
| Codes totaux | Environ 62 millions |

Les optimisations locales ont amélioré la MSE de reconstruction per-tensor.

Les contrôles techniques ont également confirmé :
- Le mapping correct des 201 tenseurs.
- Un packing identity byte-identical.
- Une reconstruction inverse correcte.

### Interprétation

Une amélioration de la reconstruction locale ne garantit pas une amélioration de la KL end-to-end.

Les optimisations indépendantes des tenseurs peuvent perturber les interactions et les compensations d'erreurs entre les différentes couches.

### Conclusion

Conserver Scale Optim et Greedy Codes comme outils de diagnostic et d'ablation, mais ne pas les utiliser comme stratégie principale d'amélioration du modèle.

---

## Expérience 2 — Layerwise Knowledge Distillation

**Résultat : dégradation de la KL globale.**

Résultats rapportés :

| Indicateur | Résultat |
|---|---:|
| Samples | 5 |
| Séquence | 256 tokens |
| Genesis KL | 0,636 |
| Challenger KL | 0,862 |
| Dégradation | Environ 35 % |
| Codes modifiés | 61 597 |

Les modifications se concentrent principalement dans les groupes de couches 6–7 et 30–31.

La MSE des hidden states s'améliore à certaines frontières de groupes, mais la KL finale se dégrade.

### Interprétation

Une loss intermédiaire sur les hidden states ne remplace pas l'optimisation de la KL des logits finaux.

L'amélioration locale d'un groupe de couches ne garantit pas une amélioration du comportement global du modèle.

### Conclusion

Ne pas utiliser la MSE layerwise comme objectif principal sans démontrer son bénéfice sur la métrique finale.

---

## Expérience 3 — End-to-End KL Training partiel

**Résultat : pipeline validé techniquement, amélioration canonique non démontrée.**

Cette expérience a permis de franchir une étape d'ingénierie importante.

### Avancées techniques

Le pipeline single-GPU fonctionne désormais avec :
- Chargement progressif du modèle 9B.
- Entraînement sans FSDP2.
- BF16.
- Adafactor.
- Gradient checkpointing.
- Gradient accumulation.
- Reprise depuis checkpoint.
- Export des paramètres.
- Packing GGUF.
- Évaluation du modèle exporté.

### Configuration

| Paramètre | Valeur |
|---|---:|
| GPU | 1× A6000 45 Go |
| Tenseurs entraînés | 32 / 201 |
| Couches entraînées | 8 / 32 |
| Paramètres latents | 469,8 millions |
| Samples train | 468 |
| Samples held-out | 32 |
| Steps | 300 |
| Codes modifiés | 1 337 |

### Résultats held-out

| Indicateur | Valeur |
|---|---:|
| KL initiale | 0,5953 |
| KL finale | 0,29217 |
| Amélioration rapportée | 50,9 % |

L'amélioration held-out est importante.

Cependant, l'évaluation canonique de l'époque donnait :

| Modèle | KL |
|---|---:|
| Genesis | 0,053752 |
| Challenger | 0,054647 |
| Écart relatif | +1,7 % |

Le challenger était donc environ 1,7 % moins bon que Genesis sur cette évaluation.

### Interprétation

Le training end-to-end fonctionne techniquement.

Mais l'amélioration sur les données held-out ne se généralise pas automatiquement au benchmark canonique.

Plusieurs hypothèses restent à tester :

1. La couverture limitée à 32 tenseurs.
2. La distribution des données d'entraînement.
3. Les hyperparamètres.
4. Le comportement du STE.
5. Le nombre limité de codes effectivement modifiés.
6. La représentativité du protocole d'évaluation.

### Conclusion

Cette expérience valide l'architecture d'entraînement single-GPU, mais pas encore la capacité à améliorer Genesis sur la distribution réelle du validateur.

---

# 4. Nouvelle étape majeure : benchmark multi-domaines P0

La dernière mise à jour introduit un benchmark construit à partir du véritable dataset Ingot.

C'est actuellement l'évolution la plus importante du projet.

## 4.1 Préparation des données

Le script `prepare_benchmark.py` :

- Télécharge le dataset Parquet.
- Filtre la configuration `qwen35_9b`.
- Effectue un échantillonnage stratifié selon les proportions des domaines.
- Utilise un classement SHA256 déterministe.
- Produit `eval_benchmark.jsonl` avec 120 samples.
- Produit `eval_holdout.jsonl` avec 30 samples.

Cette approche permet de disposer de jeux de données reproductibles et séparés.

## 4.2 Évolutions de canonical_eval.py

Le script a été renforcé avec :

- Budgets `max_answer` configurables par domaine.
- Ventilation de la KL par domaine.
- Utilisation de tous les samples fournis via `--data` par défaut.
- Garde-fou OOM.
- Filtrage des prompts dépassant 8 192 tokens.
- Chargement à la demande des logprobs du Teacher.

Ces améliorations rendent le benchmark plus exploitable et réduisent les besoins mémoire.

---

# 5. Première baseline Genesis multi-domaines

Le premier passage donne les résultats suivants :

| Indicateur | Résultat |
|---|---:|
| Samples préparés | 120 |
| Samples évalués | 78 |
| Domaines évalués | 10 / 12 |
| Genesis KL | **0,1028** |
| Self-eval delta | **0,0000** |

Le self-eval Genesis contre Genesis retourne exactement zéro différence.

C'est un contrôle important qui confirme la cohérence interne de la comparaison.

## 5.1 Résultats par domaine

| Domaine | KL/token | Samples |
|---|---:|---:|
| Math | 0,0376 | 11 |
| Date_time | 0,0661 | 6 |
| Competitive_coding | 0,0675 | 3 |
| Reasoning | 0,0675 | 9 |
| Science_hard | 0,0759 | 6 |
| Instruction_following | 0,0815 | 12 |
| Function_calling | 0,1305 | 13 |
| Policy_tool_use | 0,1432 | 7 |
| Long_context | 0,1882 | 1 |
| Knowledge | 0,2077 | 10 |

### Observations

Les domaines ne présentent pas tous la même difficulté.

Les résultats suggèrent notamment :

- Math est relativement bien maîtrisé.
- Knowledge présente une KL élevée.
- Function_calling et Policy_tool_use sont également difficiles.
- Long_context présente une KL élevée, mais son résultat repose sur un seul sample.

Ces observations peuvent guider les futures expérimentations.

Il ne faut cependant pas conclure qu'un domaine est intrinsèquement difficile à partir de quelques samples seulement.

---

# 6. Limites actuelles du benchmark

C'est actuellement le principal point de vigilance.

## 6.1 Les 42 samples exclus

Sur les 120 samples préparés, seuls 78 sont évalués.

Les 42 autres sont exclus à cause du filtre :

`MAX_PROMPT_TOKENS = 8192`

Cela entraîne plusieurs conséquences.

| Domaine | Situation |
|---|---|
| SWE | 0 sample évalué |
| Terminal | 0 sample évalué |
| Long_context | 1 sample évalué |

Le benchmark ne couvre donc pas correctement les 12 domaines.

Il faut comprendre pourquoi les prompts dépassent cette limite et vérifier si le validateur officiel accepte ces longueurs.

Si le validateur les accepte, il faudra améliorer le traitement local plutôt que supprimer les samples.

Pistes :
- Évaluation séquentielle.
- Attention optimisée.
- Gestion mémoire plus efficace.
- Chargement progressif.
- Traitement spécifique des longues séquences.

Ne pas tronquer les prompts ou les réponses sans vérifier que cela correspond au protocole officiel.

## 6.2 Budgets de réponse

La baseline actuelle utilise `--max-answer 512`.

Or les budgets configurés par domaine peuvent être nettement supérieurs.

Cette limite peut modifier les tokens évalués et donc la KL obtenue.

Il faut vérifier que les budgets locaux correspondent exactement à ceux du validateur.

## 6.3 Agrégation par domaine

Le code calcule une KL moyenne par domaine, puis agrège les résultats selon le nombre de samples.

Il faut systématiquement conserver :

- KL globale.
- KL par domaine.
- Nombre de samples par domaine.
- Nombre de tokens évalués par domaine.

Un domaine avec un seul sample peut avoir un poids important dans l'agrégation par domaine.

La représentativité du sampling est donc essentielle.

## 6.4 Cache des logprobs Teacher

Le cache doit être associé à une empreinte de configuration.

Cette empreinte devrait inclure :

- Révision du Teacher.
- Hash du dataset.
- Liste des samples.
- Configuration de rendu.
- Paramètres de tokenisation.
- Budgets de réponse.
- Paramètres d'évaluation.

Si l'un de ces éléments change, le cache doit être invalidé ou reconstruit.

Cela évite de comparer des modèles avec des logprobs Teacher issues d'une ancienne configuration.

## 6.5 Alignement avec le validateur de production

Le self-eval Genesis/Genesis à zéro est une excellente validation interne.

Mais il ne prouve pas à lui seul que le benchmark reproduit exactement le validateur de production.

Il faut encore vérifier :

- Le rendu des conversations.
- La tokenisation.
- Les masques de tokens.
- Les budgets de réponse.
- La direction KL.
- La précision numérique.
- Les logprobs du Teacher.
- L'agrégation finale.

---

# 7. Stratégie recommandée pour la suite

La nouvelle baseline change légèrement les priorités.

Avant de lancer un nouvel entraînement, il faut exploiter le benchmark multi-domaines.

## P0 — Terminer et stabiliser le benchmark

Actions :

1. Comprendre les 42 samples exclus.
2. Récupérer SWE et Terminal si ces domaines sont inclus dans le protocole officiel.
3. Améliorer la représentation de Long_context.
4. Vérifier les budgets de réponse par domaine.
5. Conserver les statistiques par domaine et par tokens.
6. Sécuriser le cache Teacher par empreinte.
7. Vérifier l'alignement avec le validateur de production.

**Critère de sortie :** benchmark reproductible, représentatif des domaines et fidèle au protocole officiel.

## P1 — Réévaluer le challenger de l'expérience 3

C'est probablement l'expérience offrant le meilleur rapport information/coût.

Le GGUF du challenger existe déjà.

Il suffit de le comparer au Genesis sur le nouveau benchmark, dans exactement les mêmes conditions.

Cette expérience permettra de déterminer si :

- Le challenger dégrade tous les domaines.
- Il améliore certains domaines et en dégrade d'autres.
- Son ancien résultat dépendait fortement du jeu de prompts utilisé.
- Il existe des gains localisés qui méritent une investigation.

Je recommande de faire cette évaluation avant toute modification supplémentaire des poids.

## P2 — Profilage de l'entraînement des 201 tenseurs

Le training partiel n'a entraîné que 32 tenseurs sur 201.

L'entraînement complet est une hypothèse intéressante à tester.

Mais il ne faut pas considérer qu'il garantira une amélioration.

Avant de louer une infrastructure coûteuse, mesurer :

- Mémoire des paramètres.
- Mémoire des gradients.
- Mémoire de l'optimizer.
- Temps par step.
- Débit d'entraînement.
- Coût total estimé.
- Stabilité de l'export.
- Stabilité de la reprise.

Tester d'abord les possibilités suivantes :

- Gradient checkpointing.
- Optimizer CPU offload.
- Chargement progressif.
- Optimisations mémoire.

L'estimation de 60 à 70 Go de VRAM doit être confirmée par un profilage réel.

Une A100 80 Go peut être une option, mais il ne faut pas réserver une machine coûteuse sans test préalable.

## P3 — Entraînement end-to-end multi-domaines

Une fois le benchmark stabilisé :

- Utiliser des données multi-domaines.
- Conserver le holdout séparé.
- Comparer 32 tenseurs et 201 tenseurs.
- Tester plusieurs learning rates.
- Sélectionner les checkpoints sur la KL de validation.
- Analyser les résultats par domaine.

Il faut modifier un seul facteur à la fois.

Par exemple :

| Expérience | Couverture | Dataset | Objectif |
|---|---|---|---|
| A | 32 tenseurs | Multi-domaines | Mesurer l'effet des données |
| B | 201 tenseurs | Même dataset | Mesurer l'effet de la couverture |
| C | 201 tenseurs | Dataset enrichi | Tester la généralisation |
| D | 201 tenseurs | Même dataset | Comparer les learning rates |

Ne pas augmenter simplement le nombre de steps sans comprendre le plateau observé dans l'expérience 3.

## P4 — Évaluation finale et soumission

Ne soumettre un modèle que s'il remplit toutes les conditions :

- GGUF valide.
- Packing vérifié.
- Benchmark représentatif.
- Comparaison directe avec Genesis.
- Gain reproductible.
- Absence de régression majeure sur les domaines.
- Résultat confirmé sur le test final.

L'objectif reste un gain d'au moins 3 % sur le King, avec une marge interne de 8 %.

---

# 8. Tableau de suivi

| Priorité | Action | État |
|---|---|---|
| P0.1 | Génération benchmark 120 + holdout 30 | Terminé |
| P0.2 | Baseline Genesis sur 78 samples | Terminé |
| P0.3 | Self-eval delta zéro | Terminé |
| P0.4 | Comprendre les samples exclus | À faire |
| P0.5 | Récupérer SWE et Terminal | À faire |
| P0.6 | Améliorer la représentation Long_context | À faire |
| P0.7 | Vérifier les budgets officiels | À faire |
| P0.8 | Sécuriser le cache Teacher | À faire |
| P1 | Réévaluer le challenger de l'expérience 3 | À faire |
| P2 | Profiler l'entraînement des 201 tenseurs | À faire |
| P3 | Entraînement end-to-end multi-domaines | À faire |
| P4 | Évaluation finale complète | À faire |
| P5 | Soumission d'un modèle gagnant | À faire |

---

# 9. Verdict final

Le projet a désormais deux acquis importants :

**1. Une infrastructure d'entraînement crédible.**

Le pipeline end-to-end fonctionne sur une seule A6000 et permet de charger, entraîner, reprendre, exporter et évaluer un modèle 9B quantifié.

**2. Une infrastructure d'évaluation beaucoup plus sérieuse.**

Le nouveau benchmark repose sur le dataset Ingot, utilise un sampling déterministe, sépare benchmark et holdout et fournit des résultats par domaine.

La baseline Genesis KL = 0,1028 sur 78 samples et 10 domaines est un premier point de référence utile.

Mais elle n'est pas encore suffisamment représentative pour être considérée comme la mesure finale de performance du subnet.

### Décision recommandée

L'ordre de travail doit être :

1. Terminer le benchmark multi-domaines.
2. Vérifier sa fidélité au validateur.
3. Réévaluer l'ancien challenger sur ce nouveau benchmark.
4. Profiler l'entraînement des 201 tenseurs.
5. Lancer des expériences end-to-end multi-domaines contrôlées.
6. Soumettre uniquement après un gain robuste sur le test final.

**L'objectif immédiat n'est pas de faire tourner un entraînement plus gros ou plus long. C'est de démontrer, avec une évaluation représentative et reproductible, qu'une modification exportée du modèle améliore réellement la KL sur la distribution du validateur.**

---

# 10. Sources

Dépôt principal :  
https://github.com/0xRozier/Ingot

Fichiers de référence :
- `PLAN.md`
- `RESULTS.md`
- `work/prepare_benchmark.py`
- `work/canonical_eval.py`

Les résultats des différentes expériences proviennent de protocoles distincts. Les KL ne doivent pas être comparées directement lorsque les jeux de données, les budgets ou les paramètres d'évaluation diffèrent.
