# Ingot — État du projet et feuille de route de développement

**Dernière mise à jour : 16 décembre 2026**

## 1. Objectif du projet

Développer un miner compétitif pour le subnet Ingot de Bittensor.

L'objectif est de produire un modèle qui minimise :

`KL(teacher || miner)`

tout en respectant :
- Les contraintes mémoire de la compétition.
- Les contraintes de structure et de métadonnées du modèle Genesis.
- La compatibilité avec le fork llama.cpp utilisé par le validateur.
- Le protocole officiel d'évaluation.
- Les règles de soumission de la compétition.

### Nouvelle cible prioritaire

À la suite de l'annonce de l'équipe Ingot, le format ternaire fixe est abandonné au profit d'une quantification libre.

La nouvelle cible prioritaire est :

| Paramètre | Valeur |
|---|---|
| Compétition | Affine 9B |
| Budget mémoire | 6 GB |
| Format | GGUF |
| Quantification | Libre, sous réserve de compatibilité |
| Référence initiale | Genesis Affine 9B |
| Runtime | Fork llama.cpp du validateur |

La référence exacte du Teacher, du Genesis, du King et du commit llama.cpp doit être vérifiée avant chaque campagne d'entraînement et chaque soumission.

L'ancien objectif `qwen35_9b:q2` devient un objectif historique et expérimental. Les futurs développements doivent prioritairement viser Affine 9B.

---

# 2. Historique des expérimentations

## Expérience 1 — Scale Optim + Greedy Codes

Objectif : améliorer la reconstruction des poids ternaires Genesis.

Résultats :
- Genesis KL : 0.07449.
- Challenger KL : 0.23178.
- Environ 2,6 millions de codes modifiés sur 62 millions.
- MSE de reconstruction améliorée sur plusieurs tenseurs.
- Mapping et packing vérifiés.

Conclusion :

L'amélioration de la MSE locale ne garantit pas une amélioration de la KL end-to-end.

Cette approche reste utile pour les diagnostics et les ablations, mais ne constitue pas une stratégie compétitive suffisante.

## Expérience 2 — Layerwise KD

Objectif : optimiser les représentations intermédiaires par distillation.

Résultats :
- Genesis KL : 0.636.
- Challenger KL : 0.862.
- Dégradation d'environ 35 % sur le protocole utilisé.

Conclusion :

L'amélioration de la MSE des hidden states ne garantit pas une meilleure distribution de sortie.

La KL finale doit rester l'objectif principal.

## Expérience 3 — End-to-End KL Training

Objectif : entraîner directement les codes quantifiés en minimisant la KL du Teacher.

Configuration :
- GPU : NVIDIA A6000 45 GB.
- 32 tenseurs entraînés sur 201.
- 8 couches full-attention sur 32.
- 469 exemples d'entraînement.
- 32 exemples held-out.
- 300 steps.
- 469,8 millions de paramètres latents.

Résultats held-out :
- KL initiale : 0.5953.
- KL finale : 0.29217.
- Amélioration : environ 50,9 %.

Le pipeline technique a été validé :
- Chargement progressif.
- BF16.
- Adafactor.
- Gradient checkpointing.
- Gradient accumulation.
- Reprise depuis checkpoint.
- Export GGUF.
- Vérification du round-trip.

Conclusion :

Le pipeline d'entraînement end-to-end fonctionne.

En revanche, la généralisation ne pouvait pas être démontrée avec le seul résultat held-out.

---

# 3. Benchmark multi-domaines v2

Une infrastructure d'évaluation plus robuste a ensuite été mise en place.

## Configuration

- 120 samples préparés.
- 117 samples retenus.
- 3 samples exclus selon la limite officielle de contexte.
- 12 domaines couverts.
- Échantillonnage déterministe.
- Limite de contexte basée sur `MAX_MODEL_LEN (36864) - answer_budget(domain)`.
- Forward en deux phases pour les prompts longs : KV cache puis answer logits.

Le self-eval Genesis contre Genesis donne :

`delta = 0.0000000000`

Cette vérification confirme la cohérence interne du calcul sur les 117 samples.

Elle ne constitue toutefois pas, à elle seule, une preuve de conformité complète avec le validateur officiel.

## Résultat de référence Genesis

KL globale rapportée :

`Genesis KL = 0.1256`

Résultats par domaine :

| Domaine | Genesis KL/token |
|---|---:|
| Math | 0.0376 |
| Date/time | 0.0661 |
| Competitive coding | 0.0675 |
| Reasoning | 0.0675 |
| Science hard | 0.0759 |
| Instruction following | 0.0815 |
| Long context | 0.1138 |
| Function calling | 0.1248 |
| Policy/tool use | 0.1408 |
| Knowledge | 0.2077 |
| SWE | 0.2498 |
| Terminal | 0.2772 |

Ce benchmark constitue une base de recherche importante.

Il reste cependant plus petit que l'évaluation de compétition annoncée pour Affine 9B : 1 760 samples.

Autre limite : le protocole utilisé pour les résultats ci-dessous est rapporté avec `max-answer=512`. Il ne faut pas supposer que ce paramètre reproduit intégralement les budgets du validateur.

---

# 4. Premier résultat positif contre Genesis

Le challenger de l'expérience 3 (`best.safetensors`) a été exporté en GGUF puis réévalué sur le benchmark multi-domaines v2.

Résultats :

| Modèle | KL globale |
|---|---:|
| Genesis | 0.1256 |
| Challenger | 0.1229 |
| Gain relatif | +2,1 % |

Calcul :

`gain = (KL_genesis - KL_challenger) / KL_genesis`

C'est le premier résultat montrant une amélioration globale contre Genesis sur le benchmark multi-domaines.

## Résultats par domaine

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

### Interprétation

Points positifs :
- Forte amélioration sur Terminal.
- Amélioration sur SWE.
- Amélioration modérée sur plusieurs autres domaines.
- Gain global positif malgré une couverture d'entraînement partielle.

Points négatifs :
- Régression importante sur Long context.
- Régressions plus modestes sur Date/time, Instruction following, Competitive coding et Science hard.

Le gain sur Terminal, domaine non couvert dans le dataset initial d'entraînement, mérite une investigation spécifique.

Il pourrait indiquer une généralisation des modifications apprises, mais cette explication reste une hypothèse.

### Limite fondamentale

Ce résultat concerne l'ancien modèle ternaire.

Il ne prouve pas que le même gain sera obtenu sur Affine 9B.

Le challenger actuel doit être conservé comme baseline historique, mais il ne faut pas investir massivement dans la poursuite de l'optimisation PQ2_0.

---

# 5. Nouvelle compétition : Affine 9B

L'équipe Ingot a annoncé :
- L'abandon du format ternaire fixe.
- La liberté de choisir les formats de quantification.
- Une limite mémoire de 6 GB pour Affine 9B.
- L'obligation de vérifier le fonctionnement du GGUF avec le fork llama.cpp exact du validateur.

La stratégie doit donc changer.

L'objectif n'est plus d'optimiser des codes ternaires, mais de rechercher la meilleure représentation possible des poids sous une contrainte mémoire.

## Principe

Trouver une quantification qui minimise :

`KL(teacher || miner)`

sous la contrainte :

`model_memory <= 6 GB`

Il faut également respecter toutes les contraintes de structure du Genesis et de compatibilité runtime.

## Pistes techniques

### A. Quantification uniforme

Évaluer plusieurs formats disponibles :
- Q2.
- Q3.
- Q4.
- Q5.
- Q6.
- Q8.

Les formats exacts doivent être sélectionnés parmi ceux réellement supportés par le fork du validateur.

Objectif : établir une baseline qualité/taille.

### B. Quantification mixte

Piste prioritaire.

Le principe est d'allouer davantage de précision aux tenseurs qui contribuent le plus à la KL.

Exemple de configuration expérimentale :

| Partie du modèle | Format potentiel |
|---|---|
| Embeddings | Q4 ou supérieur |
| Couches sensibles | Q5 |
| Couches intermédiaires | Q4 |
| Couches robustes | Q3 |
| Normes | BF16 ou type Genesis |

Ces choix ne sont que des hypothèses initiales.

La répartition doit être déterminée par les mesures, pas par une règle arbitraire.

### C. Optimisation des paramètres de quantification

Tester :
- Optimisation des scales.
- Optimisation des zero-points si le format les utilise.
- Calibration par tenseur.
- Calibration par couche.
- Optimisation tenant compte de la distribution des activations.
- Distillation end-to-end après quantification.

### D. Distillation end-to-end

Réutiliser l'infrastructure de l'expérience 3.

Adapter :
- Les paramètres optimisés.
- Les formats de poids.
- Le processus de reconstruction.
- Le STE ou les approximations de gradient nécessaires.
- L'export GGUF.
- Le chargement dans le runtime cible.

L'objectif est de minimiser directement la KL du Teacher, plutôt que de se limiter à la MSE des poids ou des hidden states.

---

# 6. Feuille de route priorisée

## P0 — Sécuriser les spécifications officielles

Avant tout entraînement important :

- [ ] Récupérer le dernier commit du dépôt Ingot.
- [ ] Lire le `llms.txt` actuel.
- [ ] Identifier le Teacher Affine 9B exact.
- [ ] Identifier le Genesis Affine 9B exact.
- [ ] Identifier le King actuel.
- [ ] Récupérer le commit précis du fork llama.cpp.
- [ ] Vérifier les formats GGUF acceptés.
- [ ] Vérifier la limite mémoire exacte et sa méthode de calcul.
- [ ] Vérifier les contraintes de tenseurs et de métadonnées.
- [ ] Vérifier le nombre de samples et les budgets de réponse du validateur.
- [ ] Identifier le protocole exact de calcul et d'agrégation de la KL.

**Livrable attendu :** un document `AFFINE_SPEC.md` contenant toutes les contraintes officielles, les versions et les commandes de validation.

Ne pas commencer une campagne coûteuse avant cette étape.

## P1 — Construire le nouveau benchmark Affine

Le benchmark 117 samples reste utile, mais il doit être adapté à la nouvelle cible.

Actions :

- [ ] Télécharger ou récupérer le Teacher Affine 9B.
- [ ] Récupérer le Genesis Affine 9B.
- [ ] Adapter le chargement du Teacher.
- [ ] Vérifier les templates de conversation et le tokenizer.
- [ ] Vérifier les budgets de réponse par domaine.
- [ ] Adapter la gestion des prompts longs.
- [ ] Reproduire le self-eval Genesis contre Genesis.
- [ ] Vérifier que la KL est exactement nulle dans les conditions attendues.
- [ ] Conserver le détail KL par domaine.
- [ ] Enregistrer les nombres de samples et de tokens évalués.

Préparer trois niveaux d'évaluation :

1. Smoke test : quelques prompts pour vérifier le pipeline.
2. Benchmark local : environ 117 samples pour les itérations rapides.
3. Évaluation de référence : protocole complet aussi proche que possible des 1 760 samples officiels.

**Livrable attendu :** un benchmark Affine reproductible, avec baseline Genesis et résultats détaillés.

## P2 — Établir les baselines de quantification

Produire plusieurs GGUF conformes.

Candidats initiaux :

| Candidat | Description |
|---|---|
| A | Genesis Affine original |
| B | Quantification uniforme Q4 |
| C | Quantification uniforme Q3 |
| D | Quantification uniforme Q5 si le budget le permet |
| E | Quantification mixte Q3/Q4 |
| F | Quantification mixte Q3/Q4/Q5 |

Pour chaque candidat, mesurer :

- Taille totale des tenseurs.
- Taille du GGUF.
- KL globale.
- KL par domaine.
- Temps d'inférence.
- Consommation mémoire.
- Compatibilité avec le fork llama.cpp.

Ne pas comparer des candidats utilisant des références Teacher ou des protocoles différents.

**Livrable attendu :** un tableau comparatif permettant d'identifier le meilleur compromis KL/mémoire.

## P3 — Identifier les tenseurs sensibles

Objectif : déterminer où investir le budget mémoire.

Expériences :

- [ ] Comparaison de plusieurs niveaux de quantification par tenseur.
- [ ] Ablation par couche.
- [ ] Ablation par groupe de couches.
- [ ] Analyse des embeddings et des normes.
- [ ] Analyse des couches attention.
- [ ] Analyse des couches MLP.
- [ ] Mesure de l'impact sur la KL globale.
- [ ] Mesure de l'impact sur chaque domaine.

Construire une estimation de la sensibilité de chaque tenseur à la quantification.

Attention : une sensibilité mesurée isolément peut différer de l'impact d'une combinaison de changements. Les interactions doivent être vérifiées.

**Livrable attendu :** un profil de sensibilité des tenseurs et une première allocation optimisée du budget mémoire.

## P4 — Optimisation end-to-end par KL

Réutiliser le pipeline d'entraînement précédent.

Adapter le système à la quantification affine et aux nouveaux formats.

Expériences à mener :

- [ ] Calibration initiale des scales.
- [ ] Optimisation directe des paramètres de quantification.
- [ ] Distillation sur plusieurs domaines.
- [ ] Sélection des tenseurs entraînables.
- [ ] Comparaison de plusieurs learning rates.
- [ ] Comparaison des stratégies STE.
- [ ] Évaluation régulière sur un holdout indépendant.
- [ ] Sauvegarde des checkpoints.
- [ ] Reprise après interruption.
- [ ] Export GGUF à chaque checkpoint pertinent.

Ne pas sélectionner un checkpoint uniquement sur la KL d'entraînement.

La sélection doit se faire sur la KL multi-domaines de validation.

## P5 — Corriger les régressions par domaine

L'expérience 3 a montré une régression de 10,5 % sur Long context.

Cette faiblesse doit être étudiée, même si les résultats appartiennent à l'ancien modèle ternaire.

Pistes :

- Ajouter des exemples longs dans le dataset d'entraînement.
- Introduire des prompts de différentes longueurs.
- Tester des budgets de réponse réalistes.
- Mesurer séparément la KL sur les séquences longues.
- Renforcer éventuellement leur contribution à la loss.
- Vérifier les interactions entre quantification des couches attention et qualité sur les longues séquences.

Ne pas sacrifier arbitrairement un domaine pour en améliorer un autre.

L'objectif reste la meilleure KL globale sous le protocole officiel.

## P6 — Validation llama.cpp

Étape obligatoire avant toute soumission.

Le validateur utilise un fork précis de llama.cpp.

Actions :

- [ ] Récupérer le commit exact.
- [ ] Compiler le fork.
- [ ] Charger le GGUF avec ce binaire.
- [ ] Vérifier toutes les métadonnées.
- [ ] Vérifier tous les tenseurs.
- [ ] Vérifier le fonctionnement des formats utilisés.
- [ ] Exécuter des générations de test.
- [ ] Vérifier le calcul des logits.
- [ ] Vérifier les longues séquences.
- [ ] Mesurer la mémoire réelle.
- [ ] Exécuter la commande officielle `ingot check-model`.

Un modèle qui fonctionne dans Transformers mais échoue dans le fork du validateur n'est pas soumissionnable.

**Aucun modèle ne doit être soumis avant cette validation.**

## P7 — Évaluation complète et soumission

Avant toute tentative compétitive :

- [ ] Évaluation complète sur le benchmark local.
- [ ] Vérification du gain contre le King actuel.
- [ ] Vérification de la marge officielle de victoire.
- [ ] Vérification de la taille.
- [ ] Vérification de la compatibilité runtime.
- [ ] Vérification du hash final.
- [ ] Vérification de la version Teacher active.
- [ ] Vérification du coût d'enregistrement.
- [ ] Vérification de la hotkey.
- [ ] Archivage de tous les résultats.

Une hotkey doit être considérée comme une tentative compétitive précieuse.

Les expérimentations doivent être effectuées localement avant de consommer une hotkey.

---

# 7. Gestion des versions et reproductibilité

Chaque résultat doit être associé à un ensemble précis de références.

Créer un manifeste pour chaque expérience contenant :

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
- Taille réelle des tenseurs.
- Résultats KL globaux.
- Résultats KL par domaine.

Les caches de logprobs du Teacher doivent être invalidés si changent :
- Le Teacher.
- Le tokenizer.
- Le chat template.
- Les données.
- Les budgets.
- Les paramètres d'évaluation.

Ne jamais comparer directement des KL calculées avec des versions différentes du Teacher ou des protocoles différents.

---

# 8. Structure de fichiers recommandée

Organiser le dépôt de recherche de la manière suivante :

```text
Ingot/
├── GPT.md
├── AFFINE_SPEC.md
├── RESULTS.md
├── configs/
│   ├── affine_baseline.yaml
│   ├── quant_uniform.yaml
│   └── quant_mixed.yaml
├── data/
│   ├── benchmark/
│   ├── holdout/
│   └── manifests/
├── scripts/
│   ├── prepare_benchmark.py
│   ├── canonical_eval.py
│   ├── quantize_baseline.py
│   ├── analyze_tensors.py
│   ├── train_kl.py
│   └── validate_gguf.py
├── experiments/
│   ├── old_ternary/
│   └── affine_9b/
│       ├── baselines/
│       ├── mixed_quant/
│       ├── distillation/
│       └── final/
└── results/
    ├── benchmark/
    ├── per_domain/
    └── manifests/
```

Cette organisation est une proposition : elle doit être adaptée aux fichiers et conventions déjà présents dans le dépôt.

---

# 9. Critères de réussite

Un modèle ne doit être considéré comme candidat à la soumission que si les conditions suivantes sont remplies :

| Critère | Condition |
|---|---|
| Teacher | Version exacte identifiée |
| Benchmark | Protocole reproductible |
| Genesis | Baseline vérifiée |
| KL globale | Gain robuste contre le King |
| KL par domaine | Régressions comprises |
| Mémoire | Sous la limite officielle |
| GGUF | Structure conforme |
| llama.cpp | Chargement et inférence validés |
| Hash | Vérifié |
| Soumission | Hotkey et compétition correctes |

Le gain doit dépasser la marge officielle avec une marge de sécurité.

Un résultat positif sur 117 samples ne suffit pas à garantir une victoire sur 1 760 samples.

---

# 10. Tableau de suivi

| Priorité | Tâche | État |
|---|---|---|
| P0 | Récupérer les spécifications Affine officielles | À faire / vérifier |
| P0 | Identifier Teacher, Genesis et King | À faire / vérifier |
| P0 | Identifier le commit llama.cpp | À faire |
| P1 | Adapter le benchmark 117 samples | À faire |
| P1 | Valider le self-eval Genesis | À faire |
| P1 | Construire le benchmark complet | À faire |
| P2 | Produire les baselines Q3/Q4/Q5 | À faire |
| P2 | Tester la quantification mixte | À faire |
| P3 | Identifier les tenseurs sensibles | À faire |
| P4 | Adapter le training end-to-end | À faire |
| P4 | Construire un dataset multi-domaines | À faire |
| P5 | Corriger les régressions par domaine | À faire |
| P6 | Valider le GGUF avec llama.cpp | À faire |
| P7 | Effectuer l'évaluation finale | À faire |
| P7 | Soumettre le meilleur modèle | En attente |

---

# 11. Décision stratégique

La priorité n'est plus de poursuivre l'optimisation du modèle ternaire historique.

Le résultat de +2,1 % contre Genesis est une preuve encourageante que l'approche end-to-end par KL peut améliorer un modèle quantifié.

Mais le véritable objectif est désormais de reproduire et dépasser ce type de gain sur Affine 9B.

La stratégie recommandée est :

1. Sécuriser les spécifications exactes de la nouvelle compétition.
2. Reproduire le benchmark sur le nouveau Teacher.
3. Construire plusieurs baselines de quantification.
4. Identifier les tenseurs les plus sensibles.
5. Optimiser la répartition du budget mémoire.
6. Appliquer la distillation end-to-end.
7. Valider le GGUF dans le runtime officiel.
8. Soumettre uniquement après une évaluation locale suffisamment robuste.

## Conclusion

Les acquis les plus importants du projet sont désormais :
- Un pipeline d'évaluation KL.
- Un benchmark multi-domaines.
- Une infrastructure de distillation end-to-end.
- Une première démonstration d'amélioration globale contre Genesis.
- Une expérience concrète de création et validation de GGUF.

Le prochain avantage compétitif doit venir de la combinaison de ces acquis avec une quantification mixte optimisée directement pour la KL.

**Objectif final : obtenir le meilleur modèle Affine 9B possible sous 6 GB, compatible avec le validateur Ingot et capable de battre le King avec une marge reproductible.**
