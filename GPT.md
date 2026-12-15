# GPT.md — Analyse technique et plan d’action Ingot SN97

**Mise à jour : 15 décembre 2026**  
**Sources :** versions actuelles de `PLAN.md` et `RESULTS.md` du dépôt Ingot.

---

# 1. Synthèse exécutive

Le projet Ingot a franchi une étape d’ingénierie importante : le pipeline d’entraînement end-to-end fonctionne désormais sur une seule GPU A6000 de 45 Go.

Les dernières expérimentations ont permis de valider :
- Le chargement progressif du modèle 9B.
- L'entraînement single-GPU sans FSDP2.
- La gestion mémoire avec BF16 et Adafactor.
- La reprise d'entraînement depuis un checkpoint.
- L'export des paramètres entraînés.
- Le packing au format GGUF PQ2_0.
- L'évaluation du modèle exporté.

Cependant, **l'expérience 3 ne permet pas encore de battre Genesis**.

Résultats de l'évaluation canonique :

| Modèle | KL |
|---|---:|
| Genesis | 0,053752 |
| Challenger | 0,054647 |
| Écart challenger | +1,7 % |

Le challenger est donc environ 1,7 % moins bon que Genesis.

Le training partiel a pourtant réduit la KL held-out de son propre protocole de 0,5953 à 0,29217, soit une amélioration de 50,9 %.

Ces deux résultats ne sont pas directement comparables : les jeux de données et les protocoles d'évaluation sont différents. La réduction de la KL held-out ne démontre donc pas une amélioration généralisable.

**Décision :** conserver le framework single-GPU, ne pas soumettre le challenger actuel et ne pas engager immédiatement une infrastructure multi-GPU coûteuse.

La prochaine priorité est de renforcer le benchmark, puis de tester un entraînement couvrant les 201 tenseurs `PrismLinear`.

---

# 2. Objectif et cadre technique

L'objectif du miner est de battre le modèle Genesis/King du subnet Bittensor Ingot (SN97), en produisant un modèle quantifié au format GGUF PQ2_0.

| Élément | Valeur |
|---|---|
| Modèle cible | `qwen35_9b:q2` |
| Teacher | `Qwen/Qwen3.5-9B` BF16 |
| Modèle de départ | Genesis GGUF `Ingot-genesis-9B-Q2` |
| Format | GGUF PQ2_0 |
| Codes | {-1, 0, +1} |
| Scales | FP16, groupes de 128 poids |
| Métrique | KL(teacher \|\| miner) |
| Référence officielle historique | KL ≈ 0,0565 |
| Objectif annoncé | Au moins 3 % meilleur que le King |
| Marge interne visée | 8 % |

Le gain relatif doit être calculé par rapport au Genesis évalué dans le même run, sur exactement les mêmes samples et avec le même protocole.

Formule :

`gain relatif = (KL_genesis - KL_candidat) / KL_genesis`

Un gain positif signifie que le candidat est meilleur.

---

# 3. Historique des expérimentations

## Expérience 1 — Scale Optim + Greedy Codes

**Résultat : échec malgré une amélioration de la MSE locale.**

Résultats :
- Genesis : KL 0,07449.
- Challenger : KL 0,23178.
- Environ 2,6 millions de codes modifiés sur 62 millions.
- Amélioration de la MSE de reconstruction per-tensor.
- Mapping des 201 tenseurs vérifié.
- Packing identity byte-identical.
- Reconstruction inverse validée.

### Interprétation

L'amélioration d'une métrique locale de reconstruction ne garantit pas une amélioration de la KL end-to-end.

L'optimisation indépendante des tenseurs semble perturber les interactions et les compensations d'erreurs entre couches.

**Conclusion :** Scale Optim et Greedy Codes restent utiles comme outils de diagnostic, mais ne constituent pas une stratégie suffisante pour améliorer directement le modèle.

## Expérience 2 — Layerwise Knowledge Distillation

**Résultat : dégradation de la KL globale.**

Résultats :
- Quick eval sur 5 samples.
- Séquence de 256 tokens.
- Genesis : KL 0,636.
- Challenger : KL 0,862.
- Dégradation d'environ 35 %.
- 61 597 codes modifiés.
- Environ 90 % des modifications concentrées dans les groupes de couches 6–7 et 30–31.

La MSE des hidden states s'améliore aux frontières des groupes, mais la KL finale se dégrade.

### Interprétation

Les hidden-state losses intermédiaires ne remplacent pas la KL des logits finaux.

L'optimisation de représentations intermédiaires peut améliorer localement le comportement d'un groupe de couches tout en dégradant le résultat global.

**Conclusion :** la distillation layerwise avec MSE des hidden states ne doit plus être utilisée comme objectif principal d'optimisation.

## Benchmark canonique — Self-eval

Le script `work/canonical_eval.py` vise à reproduire le protocole de `eval_service` :

- Rendu via `apply_chat_template`.
- Tokenisation cohérente.
- Direction KL : `KL(teacher || model)`.
- Agrégation pondérée.
- Calcul sur les tokens de réponse.
- Chargement séquentiel des modèles.

Le test Genesis contre Genesis retourne une différence exactement nulle.

C'est un contrôle logiciel important : le pipeline ne crée pas artificiellement un écart entre deux copies du même modèle.

### Limite

Ce test valide la cohérence interne du benchmark, mais ne démontre pas à lui seul une équivalence parfaite avec l'évaluation de production.

Il faut encore confronter ce benchmark à un ensemble représentatif de vrais samples du validateur.

## Expérience 3 — End-to-End KL Training sur une GPU

**Résultat : pipeline validé, amélioration canonique non obtenue.**

### Avancées d'ingénierie

Le pipeline single-GPU est désormais fonctionnel :

- Progressive GPU offload loader pour charger le modèle 9B.
- Environ 31 Go de RAM et une A6000 de 45 Go.
- Entraînement sans FSDP2.
- Couches gelées conservées en représentation exacte (`frozen_as="exact"`).
- Mixed precision BF16.
- Adafactor.
- Gradient checkpointing.
- Gradient accumulation.
- Reprise depuis checkpoint validée.
- Pipeline complet : entraînement → export → pack GGUF → canonical eval.

Pic mémoire rapporté : 38,8 Go sur 45 Go.

### Protocole d'entraînement

| Paramètre | Valeur |
|---|---:|
| Tenseurs entraînés | 32 sur 201 |
| Couches full-attention | 8 sur 32 |
| Paramètres latents | 469,8 millions |
| Samples train | 468 |
| Samples held-out | 32 |
| Longueur maximale | 2048 |
| Steps | 300 |
| LR latent | 0,01 |
| LR scales | 1e-5 |
| Loss | KL(teacher \|\| student) |

### Résultats held-out

| Mesure | Départ | Fin |
|---|---:|---:|
| Held-out KL | 0,5953 | 0,29217 |
| Amélioration | — | -50,9 % |
| Codes déplacés | 0 | 1 337 |

La réduction de KL held-out est importante.

Cependant, après le step 100, la held-out KL passe d'environ 0,29477 à 0,29217 au step 300.

Le gain supplémentaire sur les 200 steps additionnels est faible, environ 0,9 % relatif.

### Évaluation canonique

| Modèle | KL |
|---|---:|
| Genesis | 0,053752 |
| Challenger | 0,054647 |
| Différence | +1,7 % |

Le challenger est donc environ 1,7 % moins bon que Genesis.

### Limites identifiées

1. **Couverture partielle :** seuls 32 des 201 tenseurs ont été entraînés. Les 169 autres sont restés inchangés.

2. **Modifications limitées :** seulement 1 337 codes ont été déplacés selon le rapport.

3. **Généralisation incertaine :** la distribution train/held-out ne semble pas suffisamment représentative de celle du validateur.

4. **Évaluation peu diverse :** le rapport mentionne 50 évaluations, mais seulement quatre prompts builtin cyclés. Il ne s'agit donc pas de 50 prompts indépendants.

5. **Plateau :** prolonger le même run avec les mêmes paramètres semble offrir des rendements décroissants.

### Conclusion de l'expérience 3

Cette expérience démontre que le training end-to-end est techniquement réalisable sur une seule GPU.

Elle ne démontre pas encore que cette méthode améliore le modèle sur la distribution du validateur.

C'est néanmoins la piste la plus prometteuse des trois expériences, car elle optimise directement la métrique finale plutôt qu'une métrique locale intermédiaire.

---

# 4. Points de vigilance sur les métriques

## 4.1 Ne pas mélanger les protocoles

Les KL des expériences 1, 2, de la held-out de l'expérience 3 et de l'évaluation canonique ne sont pas directement comparables.

Chaque résultat doit être accompagné de :

- Hash et identifiant du dataset.
- Liste exacte des samples et domaines.
- Révisions exactes du Teacher et du Genesis.
- Paramètres de rendu et de tokenisation.
- Masque des tokens évalués.
- Direction de KL.
- Précision numérique.
- Règle d'agrégation.
- Version du code d'évaluation.

## 4.2 Diversifier l'évaluation

Le self-eval Genesis/Genesis à zéro est utile, mais quatre prompts builtin ne permettent pas de sélectionner sérieusement un candidat destiné à un benchmark d'environ 1 760 samples sur 12 domaines.

Il faut créer trois ensembles distincts :

**Train**
- Utilisé pour calculer les gradients.
- Ne doit pas servir à sélectionner les checkpoints.

**Validation**
- Utilisé pour sélectionner les checkpoints.
- Utilisé pour comparer les hyperparamètres.
- Doit contenir des samples réellement distincts.

**Test final**
- Conservé à l'écart pendant les expérimentations.
- Utilisé uniquement pour la comparaison finale.

La validation doit couvrir les différents domaines du validateur.

Le test final doit être suffisamment large pour interpréter les petites différences de KL.

## 4.3 Clarifier les références Genesis

Les documents mentionnent plusieurs valeurs :

- 0,0565 : référence officielle historique.
- 0,055488 : self-eval sur quatre prompts.
- 0,053752 : évaluation canonique de l'expérience 3.

Ces nombres ne doivent pas être considérés comme directement contradictoires sans examiner leurs corpus et leurs règles d'agrégation.

Une comparaison n'a de sens qu'avec Genesis et le challenger évalués ensemble, sur le même jeu de données et avec la même configuration.

---

# 5. Recommandations priorisées

## P0 — Consolider le benchmark avant de consommer plus de GPU

C'est la priorité absolue.

Actions :

1. Remplacer les prompts builtin cyclés par de vrais samples représentatifs du validateur.
2. Viser initialement au moins 50 à 100 samples distincts répartis sur les domaines disponibles.
3. Préparer ensuite une évaluation complète sur le corpus du validateur, soit environ 1 760 samples annoncés.
4. Exécuter Genesis et chaque candidat dans exactement le même protocole.
5. Rapporter la KL globale et la KL par domaine.
6. Conserver le nombre de tokens évalués et la dispersion par sample.
7. Ajouter un contrôle de reproductibilité.
8. Documenter les éventuels écarts avec le service officiel.

**Critère de sortie :** disposer d'un benchmark reproductible, représentatif et suffisamment aligné sur l'évaluation de production.

Ne pas engager de gros entraînement avant d'avoir atteint ce niveau de confiance.

## P1 — Tester l'entraînement sur les 201 tenseurs

C'est la prochaine expérience la plus informative.

L'expérience 3 n'a entraîné que 32 tenseurs sur 201.

Il faut maintenant tester l'entraînement de tous les tenseurs `PrismLinear`, en conservant le framework single-GPU existant.

Configuration envisagée :

- Chargement progressif.
- Gradient checkpointing.
- Reprise fiable.
- Export et packing vérifiés.
- Validation régulière.
- Optimizer CPU offload si nécessaire.

Avant de réserver une A100 80 Go, mesurer :

- Mémoire maximale.
- Temps par step.
- Mémoire des gradients.
- Mémoire optimizer.
- Temps et coût projetés.
- Stabilité de l'export.
- Stabilité du resume.

Tester d'abord les possibilités d'optimisation mémoire sur le pipeline existant.

Ne passer à une GPU plus coûteuse que si le profilage le justifie.

**Attention :** entraîner les 201 tenseurs est une hypothèse à tester, pas une garantie d'amélioration. Une couverture plus importante peut également dégrader la KL si les données ou les hyperparamètres sont inadéquats.

## P2 — Faire des expériences contrôlées

Ne pas modifier simultanément la couverture, le dataset, le learning rate et le nombre de steps.

Ordre recommandé :

1. Référence Genesis sans modification.
2. Reproduire le training partiel avec le benchmark enrichi.
3. Entraîner toutes les couches avec les mêmes données et paramètres, si faisable.
4. Comparer plusieurs learning rates latents : 0,01 / 0,003 / 0,001.
5. Tester séparément les learning rates des scales.
6. Comparer plusieurs tailles de dataset.
7. Tester une distribution multi-domaines.
8. Sélectionner les checkpoints uniquement sur la KL de validation.

Enregistrer systématiquement :

- Courbes train et validation.
- Nombre de codes modifiés.
- Évolution des scales.
- Paramètres réellement exportés.
- KL globale.
- KL par domaine.
- Temps et coût de calcul.

L'objectif est d'identifier les paramètres qui améliorent réellement la généralisation.

## P3 — Diagnostiquer le plateau et la représentation

Le faible progrès entre les steps 100 et 300 mérite une investigation.

Vérifier notamment :

- Que le STE et la projection vers les codes ternaires correspondent exactement à ce qui est exporté.
- Que les gradients atteignent bien les paramètres latents et scales attendus.
- Que les changements ne sont pas annulés ou quantifiés lors du packing.
- Si le learning rate est trop élevé au début ou trop faible en fin de run.
- Si les samples train représentent correctement les domaines de validation.
- Si la faible proportion de codes modifiés limite la capacité effective d'adaptation.

Ne pas augmenter simplement le nombre de steps avant d'avoir compris ce plateau.

## P4 — Soumission et automatisation

Ne soumettre un modèle que s'il remplit toutes les conditions suivantes :

- Il passe les contrôles d'intégrité GGUF.
- Il est évalué sur un protocole représentatif.
- Il bat Genesis d'au moins 3 % sur le même jeu de test.
- Il conserve un gain cohérent sur les différents domaines.
- Il ne présente pas de régression majeure sur certains domaines.
- Son résultat est reproductible depuis le checkpoint et la configuration archivés.

Automatiser ensuite le cycle :

Entraînement → Évaluation → Suivi expérimental → Sélection → Soumission conditionnelle.

---

# 6. Plan d'expérience recommandé

| Étape | Question | Résultat attendu |
|---|---|---|
| A | Le benchmark reflète-t-il les vrais samples ? | Validation représentative |
| B | Le run partiel est-il reproductible ? | Baseline fiable |
| C | L'entraînement des 201 tenseurs est-il faisable ? | Profil mémoire et débit |
| D | La couverture totale améliore-t-elle la KL ? | Comparaison contrôlée |
| E | Quel learning rate généralise le mieux ? | Checkpoint sélectionné par validation |
| F | Le gain tient-il sur le test complet ? | Décision de soumission |

### Règles d'arrêt

- Arrêter un run si la KL de validation se dégrade durablement.
- Ne pas prolonger un entraînement en plateau sans hypothèse testable.
- Ne pas louer une infrastructure coûteuse sans estimation préalable du temps et du coût.
- Ne pas sélectionner un modèle sur la seule KL de training.
- Ne pas sélectionner un modèle sur une held-out non alignée avec le validateur.
- Ne pas soumettre sur la base de quatre prompts uniques.

---

# 7. État du projet à refléter dans PLAN.md

Il est important que le plan de projet distingue les tâches terminées, les expérimentations non concluantes et les prochaines étapes.

## Réalisé

- Architecture d'agents et persistance.
- Mapping GGUF/HF.
- Contrôles de packing.
- Stratégies locales et layerwise testées.
- Benchmark canonique.
- Self-eval Genesis/Genesis.
- Training end-to-end single-GPU partiel.
- Reprise depuis checkpoint.
- Pipeline d'export.

## Réalisé mais non concluant

**Training full-attention :**
- Forte amélioration held-out.
- Challenger 1,7 % moins bon que Genesis sur la canonical eval rapportée.

**Benchmark canonique :**
- Cohérence interne validée.
- Diversité des prompts insuffisante pour sélectionner un candidat final.
- Alignement avec le validateur de production à confirmer.

## À faire

- Évaluation sur de vrais samples multi-domaines.
- Vérification de l'alignement exact avec le validateur de production.
- Test de faisabilité de l'entraînement des 201 tenseurs.
- Ablations contrôlées de couverture.
- Ablations contrôlées de données.
- Ablations contrôlées de learning rates.
- Test final complet avant toute soumission.

---

# 8. Verdict final

Le progrès majeur est l'ingénierie.

Le projet dispose désormais d'un pipeline end-to-end single-GPU capable de charger, entraîner, reprendre, exporter et évaluer un modèle 9B quantifié.

Le résultat scientifique reste toutefois négatif à ce stade : le challenger de l'expérience 3 ne bat pas Genesis sur l'évaluation canonique rapportée.

La baisse de KL sur la held-out ne se généralise pas encore.

La meilleure prochaine décision est donc :

1. Renforcer le benchmark avec des samples réellement distincts et représentatifs.
2. Reproduire Genesis et le training partiel sur ce benchmark.
3. Tester l'entraînement des 201 tenseurs après profilage mémoire.
4. Faire des ablations contrôlées et sélectionner les checkpoints sur validation.
5. Engager davantage de budget GPU et soumettre uniquement après un gain robuste sur le test final.

**L'objectif immédiat n'est pas de faire tourner un entraînement plus long ou plus gros. C'est de démontrer, avec une mesure fiable et reproductible, qu'une modification exportée du modèle améliore réellement la KL sur la distribution du validateur.**

---

# Sources

- `PLAN.md` — plan, architecture, état des tâches et prochaines priorités.
- `RESULTS.md` — protocoles, résultats chiffrés et diagnostics des expériences 1 à 3.

Dépôt : https://github.com/0xRozier/Ingot
