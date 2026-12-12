# GPT.md --- Analyse des expérimentations Ingot et recommandations

**Projet :** Ingot Miner --- Bittensor SN97\
**Périmètre :** analyse de `PLAN.md` et `RESULTS.md` du dépôt
`0xRozier/Ingot`\
**Date de rédaction :** 12 décembre 2026

> Ce document synthétise les résultats consignés dans le dépôt et
> propose une feuille de route expérimentale. Les recommandations sont
> des hypothèses à tester, pas des garanties d'amélioration.

## 1. Résumé exécutif

Deux familles d'optimisation ont été testées sur le Genesis Qwen3.5-9B
Q2 :

1.  **Optimisation locale per-tensor** : optimisation analytique des
    scales, puis modifications greedy des codes ternaires.
2.  **Layerwise Knowledge Distillation** : optimisation séquentielle de
    groupes de couches avec une loss MSE sur les hidden states.

Dans les deux cas, les objectifs locaux se sont améliorés, mais la KL
mesurée sur le modèle complet s'est dégradée. Le résultat le plus
important est donc méthodologique :

**Une baisse de l'erreur de reconstruction des poids ou de la MSE des
hidden states intermédiaires ne garantit pas une baisse de
`KL(teacher || student)` en sortie du modèle.**

Les observations sont compatibles avec l'hypothèse que les erreurs de
quantification et leurs compensations à travers les couches contribuent
au bon comportement global du Genesis. Une optimisation locale peut
détruire une partie de ces compensations.

La priorité recommandée est de fiabiliser le benchmark, puis de tester
une optimisation **end-to-end**, initialisée depuis le Genesis et guidée
directement par la KL finale, tout en limitant les changements apportés
au modèle.

------------------------------------------------------------------------

## 2. Contexte du projet

D'après `PLAN.md` :

-   **Subnet :** Bittensor Ingot, SN97.
-   **Famille ciblée dans le plan :** `qwen35_9b:q2`.
-   **Teacher :** `Qwen/Qwen3.5-9B` en BF16.
-   **Student de départ :** Genesis GGUF PQ2_0, environ 2,3--2,4 Go
    selon le document.
-   **Format :** GGUF PQ2_0, codes ternaires `{-1, 0, +1}` et scales
    FP16 par groupes de 128 poids.
-   **Métrique cible :** `KL(teacher || student)` sur les answer tokens.
-   **Seuil de compétition mentionné dans le plan :** au moins 3 %
    meilleur que le King ; objectif interne de 8 % pour conserver une
    marge.

L'architecture logicielle prévoit sept agents coordonnés par un event
bus `asyncio`, avec persistance SQLite : Scout, Data Agent, Trainer,
Evaluator, Submitter, Experiment Tracker et Orchestrator.

Les stratégies prévues dans le plan sont :

  -----------------------------------------------------------------------
  Stratégie               Principe                Ressource indiquée dans
                                                  le plan
  ----------------------- ----------------------- -----------------------
  Scale Optim             Solution analytique     CPU
                          pour les scales         

  Greedy Codes            Flip de codes ternaires 1 GPU indiqué,
                          puis réoptimisation des expérience exécutée sur
                          scales                  CPU

  Layerwise KD            Distillation par        8 GPU estimés dans le
                          groupes de couches      plan

  Gradient Train          Optimisation end-to-end 8 GPU estimés dans le
                                                  plan
  -----------------------------------------------------------------------

Le pipeline initial envisagé est
`scale_optim → greedy_codes → scale_optim → layerwise_kd → scale_optim`.

------------------------------------------------------------------------

## 3. Expérience 1 --- Scale Optim + Greedy Codes

### Hypothèse

Optimiser séparément les scales, puis modifier les codes ternaires qui
réduisent le plus l'erreur de reconstruction par tenseur, devait réduire
l'erreur de quantification et améliorer la KL globale.

### Protocole consigné

1.  Optimisation analytique des scales :
    `s* = (cᵀ @ w_rotated) / (cᵀ @ c)`.
2.  Greedy Codes : évaluation des flips ternaires et application des
    modifications jugées les plus bénéfiques localement.
3.  Repackaging du delta dans un GGUF via `miner.ternary.pack`.
4.  Évaluation avec `eval_smoke.py`.

### Résultats

  Métrique                               Genesis             Challenger
  ----------------------------------- ---------- ----------------------
  KL (`eval_smoke.py`, pod 2×A6000)      0,07449                0,23178
  Reconstruction MSE per-tensor         Baseline              Améliorée
  Codes modifiés                             ---   Environ 2,6 M / 62 M
  Scales négatives                           ---              77 / 62 M

La KL du challenger est environ **3,11 fois** celle du Genesis sur cette
évaluation, donc nettement moins bonne.

### Contrôles effectués selon RESULTS.md

Le journal indique que les causes suivantes ont été vérifiées et
écartées :

-   Les scales négatives : seulement 77 cas sur environ 62 millions.
-   Le mapping des tenseurs : 201/201 tenseurs mappés.
-   Le packing : test d'identité byte-identical.
-   La reconstruction inverse : MSE per-tensor améliorée.

### Interprétation

Le diagnostic proposé dans le journal est que l'optimisation
indépendante des tenseurs détruit des corrélations d'erreurs entre
couches. Le Genesis ayant été entraîné conjointement, certaines erreurs
de quantification peuvent se compenser dans le passage complet du
réseau.

Cette interprétation est plausible et cohérente avec les résultats, mais
elle doit être considérée comme une **hypothèse explicative**, pas comme
une preuve formelle de la structure exacte des compensations.

**Conclusion pratique :** ne pas utiliser la baisse de MSE per-tensor
comme critère de sélection d'un candidat. Toute modification doit être
évaluée sur la métrique globale officielle.

------------------------------------------------------------------------

## 4. Expérience 2 --- Layerwise Knowledge Distillation

### Hypothèse

Optimiser des groupes de couches plutôt que chaque tenseur
individuellement devait préserver davantage les interactions locales. La
loss utilisée était une MSE entre hidden states du Teacher et du Student
aux frontières des groupes.

### Protocole consigné

-   Teacher BF16 et Student compact chargés sur GPU.
-   Groupes de deux couches consécutives.
-   Conversion des `PrismLinear` du groupe en paramètres entraînables
    (latent float32 avec STE).
-   Forward Teacher pour obtenir les hidden states d'entrée et cibles du
    groupe.
-   Forward Student limité au groupe considéré.
-   Loss : `MSE(normalize(h_student), normalize(h_target))`.
-   Adam, LR latent `0.02`, LR scale `1e-5`.
-   200 steps par groupe ; conservation du meilleur checkpoint selon la
    MSE.
-   Reconversion en mode frozen avant de passer au groupe suivant.

### Résultats

  Métrique                                          Genesis   Challenger
  ----------------------------------------------- --------- ------------
  KL (`quick_eval.py`, 5 samples, séquence 256)       0,636        0,862
  Codes modifiés                                        ---       61 597
  Temps d'entraînement                                  ---   42 minutes

La KL du challenger est environ **35,5 % supérieure** à celle du Genesis
sur ce test rapide.

Le journal rapporte une amélioration de la MSE des hidden states à
chaque frontière de groupe, sans amélioration de la KL globale.

### Répartition des flips

Les groupes 6--7 et 30--31 concentrent environ 55 000 des 61 597 flips,
soit près de 90 %.

  Groupe de couches     Codes flippés
  ------------------- ---------------
  0--1                            133
  2--3                             12
  4--5                            524
  6--7                       \~44 000
  8--9                          1 158
  10--11                        1 046
  12--13                          855
  14--15                          838
  16--17                          593
  18--19                        1 539
  20--21                            6
  22--23                           10
  24--25                            0
  26--27                          252
  28--29                           96
  30--31                       11 406

Ces concentrations indiquent où l'optimiseur local a trouvé des
modifications selon son objectif MSE. Elles ne démontrent pas que ces
groupes sont ceux dont la modification améliorerait le plus la KL
finale.

### Interprétation

Trois explications sont avancées dans RESULTS.md :

1.  La MSE des hidden states intermédiaires n'est pas la même fonction
    objectif que `KL(logits_teacher || logits_student)`.
2.  Les groupes sont optimisés séquentiellement : les modifications d'un
    groupe changent le contexte dans lequel les groupes suivants sont
    entraînés.
3.  Les compensations d'erreurs entre groupes peuvent être perdues.

**Conclusion pratique :** la distillation par groupes, avec la MSE
intermédiaire comme objectif de sélection, n'a pas amélioré la métrique
recherchée. Ne pas relancer cette stratégie à l'identique sans modifier
la fonction objectif et le protocole de validation.

------------------------------------------------------------------------

## 5. Comparabilité des deux expériences : point de vigilance majeur

Les chiffres de KL des deux expériences ne sont **pas directement
comparables** :

-   Expérience 1 : Genesis à `0,07449`, mesuré avec `eval_smoke.py` sur
    le pod.
-   Expérience 2 : Genesis à `0,636`, mesuré avec `quick_eval.py`,
    seulement 5 samples et une séquence de 256 tokens.
-   Le contexte indique aussi une valeur officielle Genesis de `0,0565`
    dans `eval_smoke.py`.

Ces écarts peuvent provenir des corpus, des samples, du masquage des
answer tokens, de la longueur de séquence, du traitement des logits, de
la précision numérique ou d'autres différences d'implémentation.

Il ne faut donc pas conclure que l'expérience 2 est plus ou moins
mauvaise que l'expérience 1 en comparant simplement `0,862` à `0,23178`.

### Action impérative : un benchmark canonique

Avant toute nouvelle campagne GPU, construire un évaluateur local aligné
sur le protocole officiel :

-   Même revision du Teacher et du Genesis.
-   Même dataset et mêmes exemples.
-   Même ordre et même longueur des séquences.
-   Même définition du masque des answer tokens.
-   Même sens de la KL : `KL(teacher || student)`.
-   Même température et mêmes traitements des logits.
-   Même précision numérique et même stratégie d'agrégation.
-   Genesis et candidat évalués dans le même processus, sur les mêmes
    batches.

Pour chaque run, enregistrer les identifiants de révision, le hash des
fichiers, la configuration, les seeds, le nombre de tokens évalués, la
KL agrégée et, si possible, les KL par sample et par domaine.

Ajouter un test de référence : le Genesis évalué contre lui-même doit
produire une KL nulle ou proche de zéro, selon la précision et les
détails de l'implémentation.

Ne jamais sélectionner un candidat à partir d'une métrique smoke ou d'un
corpus d'entraînement. Le benchmark rapide sert à éliminer des candidats
; la décision finale doit reposer sur le protocole officiel complet.

------------------------------------------------------------------------

## 6. Recommandation principale --- passer à une optimisation end-to-end

La prochaine hypothèse à tester est une optimisation end-to-end
initialisée depuis le Genesis, avec une loss directement liée à la
sortie du modèle.

### Objectif

Minimiser :

`L_KL = KL(P_teacher || P_student)`

sur les positions de tokens et les exemples conformes au protocole
Ingot.

Le gradient doit traverser l'ensemble du modèle Student, afin que les
modifications de différentes couches puissent être coordonnées.

### Approche expérimentale proposée

1.  Initialiser strictement depuis le Genesis.
2.  Conserver l'architecture et les contraintes de représentation PQ2_0
    attendues à la soumission.
3.  Utiliser une paramétrisation différentiable des codes/poids latents
    (par exemple STE), en veillant à ce que le modèle exporté respecte
    exactement le format cible.
4.  Calculer la KL sur les logits finaux Teacher/Student et sur les
    answer tokens attendus.
5.  Commencer par un learning rate faible et peu de steps.
6.  Sauvegarder fréquemment des checkpoints.
7.  Réévaluer les checkpoints avec le benchmark canonique.
8.  Ne conserver que les candidats qui améliorent la KL de validation,
    puis confirmer avec l'évaluation complète.

### Grille initiale de tests

Les learning rates ci-dessous sont des points de départ expérimentaux,
pas des valeurs garanties :

-   `1e-5`
-   `5e-6`
-   `1e-6`
-   `5e-7`

Faire varier séparément le learning rate, le nombre de steps et les
paramètres de régularisation. Éviter de lancer une grande recherche
hyperparamétrique avant d'avoir un run end-to-end minimal reproductible.

### Préserver la proximité du Genesis

Tester une régularisation qui limite les changements excessifs par
rapport au Genesis :

`L_total = L_KL + λ * L_distance(student, genesis)`

La définition de `L_distance` doit respecter la représentation réelle du
modèle (codes ternaires, scales et tenseurs non quantifiés). Tester
plusieurs valeurs de `λ` et comparer les compromis sur validation.

Cette régularisation est une piste à évaluer, pas une condition
nécessaire : elle peut aider à limiter les dérives, mais aussi empêcher
une amélioration utile si elle est trop forte.

### Ressources matérielles

Le plan estime que le training end-to-end peut nécessiter 8 GPU.
RESULTS.md rapporte une expérience Layerwise KD sur un pod 1×A6000 de 45
Go et une évaluation sur 2×A6000. Cela ne démontre pas qu'un
entraînement end-to-end complet tiendra sur cette configuration.

Avant de louer 8×A100, faire un test de faisabilité court pour mesurer
: - mémoire GPU maximale ; - mémoire des activations, gradients et états
de l'optimiseur ; - débit tokens/seconde ; - coût par step ; - stabilité
numérique ; - possibilité de checkpoint/reprise.

N'engager une infrastructure plus coûteuse qu'après avoir confirmé que
le calcul de la loss end-to-end et le backward complet fonctionnent.

------------------------------------------------------------------------

## 7. Exploiter les résultats existants sans répéter les erreurs

Les expériences précédentes restent utiles comme instruments de
diagnostic.

### A. Conserver Scale Optim et Greedy Codes comme outils d'analyse

Ne pas les utiliser comme pipeline de production autonome pour modifier
le King tant que leur effet KL global reste négatif.

Ils peuvent cependant servir à : - mesurer les erreurs de reconstruction
; - produire des cartes d'erreur par tenseur ; - proposer des régions
candidates à analyser ; - établir des baselines et des contrôles.

### B. Réutiliser l'analyse des groupes de couches avec prudence

Les groupes 6--7 et 30--31 méritent une investigation supplémentaire,
car ils concentrent les flips dans l'expérience Layerwise KD.

Mais il faut mesurer leur **sensibilité causale sur la KL finale** avant
de leur allouer davantage de capacité d'entraînement.

Une méthode possible : - construire des candidats où une seule région
est modifiée ; - mesurer la KL globale sur un petit jeu fixe ; -
comparer avec Genesis ; - répéter avec plusieurs seeds ou sous-ensembles
; - vérifier les résultats sur un jeu de validation indépendant.

Les tests d'ablation doivent rester diagnostiques : une région peut
avoir une grande erreur locale sans offrir de gain global lorsqu'elle
est modifiée.

### C. Construire un tableau de suivi expérimental

Chaque expérience devrait enregistrer au minimum :

  Champ                Description
  -------------------- ----------------------------------
  `experiment_id`      Identifiant unique
  `base_model_hash`    Hash du Genesis/King de départ
  `teacher_revision`   Revision exacte du Teacher
  `dataset_revision`   Revision du corpus
  `method`             Stratégie et version du code
  `config_hash`        Hash de la configuration
  `seed`               Seed aléatoire
  `train_loss`         Loss d'entraînement
  `validation_kl`      KL sur validation canonique
  `official_eval_kl`   KL complète si exécutée
  `changed_codes`      Nombre de codes modifiés
  `runtime`            Durée
  `gpu_cost`           Coût cloud
  `artifact_hash`      Hash du GGUF final
  `status`             En cours, rejeté, validé, soumis

------------------------------------------------------------------------

## 8. Feuille de route priorisée

### P0 --- Fiabiliser la mesure

-   [ ] Unifier `eval_smoke.py` et `quick_eval.py` autour d'une
    définition de métrique clairement documentée.
-   [ ] Reproduire la valeur de référence Genesis avec le protocole
    officiel.
-   [ ] Vérifier le sens de la KL, le masque answer tokens et
    l'agrégation.
-   [ ] Ajouter le test Genesis contre Genesis.
-   [ ] Sauvegarder les revisions, hashes et configurations de chaque
    run.

**Critère de sortie :** le benchmark reproduit la baseline Genesis et
donne des résultats stables.

### P1 --- Prototype end-to-end à petite échelle

-   [ ] Initialiser le Student depuis le Genesis.
-   [ ] Faire un forward Teacher/Student sur un batch conforme.
-   [ ] Calculer la KL finale sur les answer tokens.
-   [ ] Vérifier que le backward traverse les couches attendues.
-   [ ] Vérifier que les paramètres optimisés sont bien ceux qui seront
    exportés.
-   [ ] Effectuer un run court avec learning rate faible.
-   [ ] Sauvegarder plusieurs checkpoints et comparer leur KL de
    validation.

**Critère de sortie :** le pipeline end-to-end est techniquement
correct, reproductible et ne dégrade pas systématiquement la KL de
validation.

### P2 --- Optimisation contrôlée

-   [ ] Tester la grille de learning rates.
-   [ ] Tester plusieurs nombres de steps.
-   [ ] Tester la régularisation de proximité au Genesis.
-   [ ] Comparer les runs avec plusieurs seeds.
-   [ ] Utiliser les weak spots comme signal de diagnostic, sans imposer
    une optimisation locale isolée.
-   [ ] Confirmer les meilleurs candidats sur un jeu indépendant.

**Critère de sortie :** un gain KL reproductible sur validation, pas
seulement une baisse de loss d'entraînement.

### P3 --- Validation officielle et soumission

-   [ ] Packager en GGUF PQ2_0.
-   [ ] Exécuter `ingot check-model` pour la famille et la
    quantification ciblées.
-   [ ] Exécuter l'évaluation complète alignée sur le protocole
    officiel.
-   [ ] Vérifier le seuil requis par rapport au King courant.
-   [ ] Conserver une marge de sécurité avant toute soumission.
-   [ ] Soumettre uniquement après validation complète.

### P4 --- Automatisation

-   [ ] Brancher le pipeline validé au daemon.
-   [ ] Déclencher les campagnes à partir des changements de King.
-   [ ] Ajouter des limites de budget et des arrêts automatiques.
-   [ ] Conserver les meilleurs checkpoints et les artefacts.
-   [ ] Activer le provisionnement GPU automatique seulement après
    validation des stratégies.

------------------------------------------------------------------------

## 9. Décisions recommandées

  -----------------------------------------------------------------------
  Sujet                               Décision
  ----------------------------------- -----------------------------------
  Scale Optim                         Garder comme outil d'analyse ; ne
                                      pas supposer qu'il améliore la KL

  Greedy Codes                        Garder pour diagnostics/ablation ;
                                      ne pas l'utiliser seul pour
                                      produire un challenger

  Layerwise KD avec MSE hidden states Suspendre cette version

  End-to-end avec KL finale           Priorité de recherche

  Weak spots                          Utiliser pour orienter l'analyse,
                                      puis vérifier par ablation globale

  Benchmark                           Unifier avant toute nouvelle
                                      dépense GPU

  Infrastructure 8×A100               Ne louer qu'après un test de
                                      faisabilité et un budget estimé
  -----------------------------------------------------------------------

## 10. Conclusion

Les deux expériences ont apporté une information importante : les
objectifs locaux utilisés jusqu'ici ne prédisent pas correctement la
métrique de compétition.

-   Scale Optim + Greedy Codes améliore la reconstruction per-tensor,
    mais dégrade fortement la KL.
-   Layerwise KD améliore la MSE des hidden states aux frontières de
    groupes, mais dégrade également la KL globale.
-   Les groupes 6--7 et 30--31 concentrent la majorité des flips de la
    deuxième expérience, sans que cela se traduise par un gain
    end-to-end.

La suite logique est de mesurer correctement, puis d'optimiser le modèle
complet avec un objectif directement aligné sur la KL finale. Le
fine-tuning end-to-end initialisé depuis le Genesis est donc la piste
prioritaire à tester --- pas un résultat déjà acquis.

**Règle de décision pour la suite : aucun candidat ne doit être
considéré comme une amélioration tant qu'il n'a pas battu le
Genesis/King sur une évaluation comparable, reproductible et alignée sur
le protocole officiel Ingot.**

------------------------------------------------------------------------

## Sources

-   Repository du miner : https://github.com/0xRozier/Ingot
-   Plan du projet :
    https://github.com/0xRozier/Ingot/blob/master/PLAN.md
-   Journal des résultats :
    https://github.com/0xRozier/Ingot/blob/master/RESULTS.md
-   Repository upstream Ingot : https://github.com/DendriteLabs/ingot
