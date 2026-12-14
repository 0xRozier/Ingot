# Résultats expérimentaux — Ingot Miner

Journal des expériences menées pour optimiser le modèle ternaire PQ2_0 sur SN97.

## Contexte

- **Modèle de base** : genesis GGUF (`Ingot-genesis-9B-Q2.gguf`, 2.3 GB)
- **Teacher** : Qwen/Qwen3.5-9B (BF16, 18 GB)
- **KL du roi (genesis)** : 0.0565 (eval_smoke.py officiel), 0.075 (mesuré sur notre pod)
- **Cible** : KL < 0.0548 (3% mieux que le roi)
- **Budget GPU** : Lium (SN51), solde initial ~$17, restant ~$13.30

---

## Expérience 1 : Scale Optim + Greedy Codes

**Date** : 10–11 décembre 2026

### Hypothèse

Optimiser indépendamment les scales (solution analytique fermée) et les codes (flip greedy du bit le plus bénéfique) devrait réduire l'erreur de reconstruction per-tensor et donc améliorer le KL.

### Protocole

1. **Scale optim** : pour chaque tenseur, `s* = (c^T @ w_rotated) / (c^T @ c)` — O(1) par tenseur, CPU only
2. **Greedy codes** : pour chaque tenseur, évaluer le gain de chaque flip (-1↔0, 0↔1, -1↔1), appliquer les meilleurs — vectorisé, CPU
3. **Pack** : empaqueter le delta (codes + scales) dans un GGUF via `miner.ternary.pack`

### Résultats

| Métrique | Genesis | Scale optim + Greedy codes |
|----------|---------|---------------------------|
| KL (eval_smoke.py, pod 2×A6000) | 0.07449 | 0.23178 |
| Reconstruction MSE per-tensor | baseline | améliorée |
| Codes flippés | — | ~2.6M / 62M total |
| Scales négatives | — | 77/62M (négligeable) |

**Verdict** : **KL 3.1x pire** malgré une MSE per-tensor améliorée.

### Diagnostic

- Vérifié que le problème n'est PAS dû à :
  - Scales négatives (seulement 77 sur 62M)
  - Mapping tenseur incorrect (201/201 tenseurs mappés correctement)
  - Bug de packing (identity test = fichier byte-identical)
  - Erreur de reconstruction inversée (vérifiée per-tensor, MSE bien meilleure)

- Le problème EST dû à : **l'optimisation per-tensor casse la compensation inter-couches**
  - Le genesis est entraîné end-to-end (8×A100, FSDP2)
  - Les erreurs de quantization entre couches sont corrélées et se compensent partiellement
  - Optimiser chaque tenseur indépendamment détruit ces corrélations

### Hardware

- Scale optim : CPU local, ~10 min
- Greedy codes : CPU local, vectorisé, checkpoints per-tensor
- Eval : pod Lium `noble-shark-4a` (2×A6000, $1.68/h), avec `INGOT_LLAMA_PER_GPU=2`

---

## Expérience 2 : Layerwise Knowledge Distillation

**Date** : 12 décembre 2026

### Hypothèse

Entraîner par groupes de couches (au lieu de per-tensor) devrait capturer les interactions intra-groupe et mieux préserver la cohérence du modèle. Minimiser la MSE des hidden states aux frontières de groupes (toutes les 2 couches) devrait aligner le student sur le teacher.

### Protocole

1. Charger teacher BF16 + student frozen (compact, codes int8 + scales fp16) sur GPU
2. Pour chaque groupe de 2 couches consécutives :
   - Convertir les PrismLinear du groupe en mode trainable (latent float32 + STE)
   - Forward teacher → extraire hidden states h_in (entrée du groupe) et h_target (sortie du groupe)
   - Forward student à travers le groupe uniquement
   - Loss = MSE(normalize(h_student), normalize(h_target))
   - Adam optimizer, LR latent=0.02, LR scale=1e-5
   - 200 steps, best checkpoint par MSE
   - Reconvertir en mode frozen, appliquer les codes/scales optimaux

### Résultats

| Métrique | Genesis (king) | Layerwise KD (challenger) |
|----------|----------------|--------------------------|
| KL (quick_eval.py, 5 samples, seq=256) | 0.636 | 0.862 |
| Codes flippés | — | 61,597 |
| Temps d'entraînement | — | 42 min |

**Verdict** : **KL 35% pire**, malgré une MSE des hidden states améliorée à chaque frontière de couche.

### Détail par groupe de couches

| Couches | Codes flippés | Best MSE loss | Commentaire |
|---------|--------------|---------------|-------------|
| 0-1     | 133          | 0.000005      | Couches bien optimisées dans genesis |
| 2-3     | 12           | 0.000007      | Quasi-aucun changement nécessaire |
| 4-5     | 524          | 0.000010      | Léger ajustement |
| 6-7     | ~44,000      | 0.000012      | Couche problématique, beaucoup de room |
| 8-9     | 1,158        | 0.000015      | Modéré |
| 10-11   | 1,046        | 0.000014      | Modéré |
| 12-13   | 855          | 0.000012      | Modéré |
| 14-15   | 838          | 0.000013      | Modéré |
| 16-17   | 593          | 0.000015      | Modéré |
| 18-19   | 1,539        | 0.000021      | Plus de room ici |
| 20-21   | 6            | 0.000017      | Quasi-rien |
| 22-23   | 10           | 0.000016      | Quasi-rien |
| 24-25   | 0            | 0.000012      | Aucun changement |
| 26-27   | 252          | 0.000013      | Léger |
| 28-29   | 96           | 0.000013      | Léger |
| 30-31   | 11,406       | 0.000025      | Dernières couches, beaucoup de room |

Les couches 6-7 et 30-31 concentrent 90% des flips (55k/61k). Ces couches ont le plus d'erreur de quantization mais les modifier n'améliore pas le KL end-to-end.

### Diagnostic

La MSE des hidden states à chaque frontière de couche diminue, mais ça ne se traduit pas en meilleur KL car :
1. La loss MSE sur les hidden states intermédiaires **n'est pas la même métrique** que KL(logits_teacher || logits_student)
2. Les groupes sont entraînés **séquentiellement** : les améliorations d'un groupe deviennent le "nouveau baseline" pour le suivant, sans garantie de cohérence globale
3. Le genesis bénéficie de **cancellation d'erreurs inter-groupes** que notre approche par groupe ne peut pas reproduire

### Hardware

- Training : pod Lium `zesty-matrix-d6` (1×A6000 45GB, $0.67/h)
- Eval : même pod, quick_eval.py séquentiel
- Coût total : ~$1.00

---

## Benchmark canonique (P0)

**Date** : 14 décembre 2026

### Motivation

Les expériences 1 et 2 utilisaient des méthodes d'évaluation différentes (eval_smoke.py pour l'exp 1, quick_eval.py ad hoc pour l'exp 2), rendant les résultats difficilement comparables. Avant d'investir plus de budget GPU, il fallait un benchmark canonique aligné exactement sur le protocole officiel du validateur.

### Implémentation (`work/canonical_eval.py`)

Benchmark en pure PyTorch qui reproduit exactement le protocole `eval_service` :
- **Rendering** : `apply_chat_template` + `encode` identique à `eval_service.run._render()`
- **Direction KL** : `KL(teacher || model) = sum(p_teacher * (log_teacher - log_model))`
- **Agrégation** : per-domain pondéré par nombre de tokens, domaines pondérés par nombre de samples
- **Scope** : tous les tokens de la réponse (len(answer) predictions)
- **Modèles** : chargés séquentiellement (teacher en subprocess pour libérer la VRAM)

### Validation : Self-eval (genesis vs genesis)

| Métrique | King (genesis) | Challenger (genesis) |
|----------|---------------|---------------------|
| KL agrégé | 0.055488 | 0.055488 |
| Delta | **0.0000000000** | — |

Per-sample :

| Sample | Prompt | KL/token | Top-1 agreement |
|--------|--------|----------|-----------------|
| s0 (sky is blue) | 21 tokens | 0.0452 | 95.3% |
| s1 (fibonacci) | 22 tokens | 0.0389 | 92.2% |
| s2 (17*23) | 24 tokens | 0.0662 | 93.8% |
| s3 (romeo & juliet) | 23 tokens | 0.0716 | 96.1% |

**Verdict** : Delta exactement 0, benchmark déterministe et correct.

### Observations

- Genesis KL = **0.0555** sur 4 prompts built-in, cohérent avec le KL officiel de 0.0565 sur 1760 samples
- Top-1 agreement moyen : 94.3% — le modèle ternaire reproduit bien les prédictions du teacher
- Le benchmark tourne sur RTX 4090 (24GB) en ~2 min grâce au subprocess pattern pour le teacher

### Hardware

- Pod Lium `calm-lion-ae` (1×RTX 4090 24GB, $0.33/h)
- Coût total : ~$0.13

---

## Conclusions

### Ce qui ne marche pas (et pourquoi)

| Approche | Problème fondamental |
|----------|---------------------|
| Optimisation per-tensor (scale optim, greedy codes) | Détruit la compensation inter-couches |
| Optimisation per-layer (layerwise KD) | La MSE hidden states ≠ KL end-to-end, compensation inter-groupes détruite |
| Toute optimisation locale | Le genesis est un optimum local du training end-to-end. Toute perturbation locale le dégrade. |

### Ce qui marcherait (théoriquement)

1. **Training end-to-end avec initialisation genesis** : reprendre le pipeline upstream (`miner.ternary.train`), initialiser depuis genesis, fine-tune avec LR très bas et peu de steps. Nécessite 8×A100 80GB.

2. **Training end-to-end from scratch avec meilleur data** : même pipeline que les mineurs compétitifs mais avec data sélectionné pour cibler les weak spots du roi.

3. **Distillation end-to-end** : comme layerwise KD mais avec la loss KL sur les logits finaux au lieu de MSE sur les hidden states intermédiaires. Nécessite de faire passer le gradient à travers tout le modèle (8×A100 avec FSDP2).

### Leçon principale

> **On ne peut pas améliorer un modèle entraîné end-to-end par des optimisations locales.**
> Le genesis GGUF est le résultat d'un training joint qui crée des corrélations d'erreurs entre toutes les couches. Ces corrélations sont précieuses (elles réduisent le KL) mais invisibles au niveau d'un tenseur ou d'un groupe de couches. Les détruire est facile ; les recréer nécessite du training end-to-end.
