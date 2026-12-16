# Résultats expérimentaux — Ingot Miner

Journal des expériences menées pour optimiser le modèle sur SN97.

## Contexte

**Ancienne compétition (qwen35_9b.q2, terminée)**
- Modèle de base : genesis GGUF (`Ingot-genesis-9B-Q2.gguf`, 2.3 GB, format ternaire PQ2_0)
- Teacher : Qwen/Qwen3.5-9B (BF16, 18 GB), fixe
- KL du roi (genesis) : 0.0565 (eval_smoke.py officiel), 0.1256 (benchmark 117 samples)

**Nouvelle compétition (affine_9b.6gb, active depuis 15 décembre)**
- Modèle de base : genesis GGUF (`Ingot-genesis-Affine-9B-6GB.gguf`, 5.6 GB, Q4_K_M)
- Teacher : `dendriteholdings/Affine-9B-head` (BF16, 17.9 GB), **rotatif** (lun/jeu 12:00 UTC)
- Format : n'importe quel GGUF dans la limite mémoire de **6 GB**
- Marge KL : 3%
- Budget GPU : Lium (SN51), solde initial ~$17, restant ~$5.80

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

**Date** : 14–15 décembre 2026

### Motivation

Les expériences 1 et 2 utilisaient des méthodes d'évaluation différentes (eval_smoke.py pour l'exp 1, quick_eval.py ad hoc pour l'exp 2), rendant les résultats difficilement comparables. Avant d'investir plus de budget GPU, il fallait un benchmark canonique aligné exactement sur le protocole officiel du validateur.

### Implémentation (`work/canonical_eval.py`)

Benchmark en pure PyTorch qui reproduit exactement le protocole `eval_service` :
- **Rendering** : `apply_chat_template` + `encode` identique à `eval_service.run._render()`
- **Direction KL** : `KL(teacher || model) = sum(p_teacher * (log_teacher - log_model))`
- **Agrégation** : per-domain pondéré par nombre de tokens, domaines pondérés par nombre de samples
- **Scope** : tous les tokens de la réponse (len(answer) predictions)
- **Modèles** : chargés séquentiellement (teacher en subprocess pour libérer la VRAM)
- **Per-domain budgets** : `DOMAIN_MAX_ANSWER` applique les budgets tokens du validateur, cappés par `--max-answer`
- **OOM guard** : `try/except torch.cuda.OutOfMemoryError` sur `get_answer_logprobs` et `generate_answer`
- **Prompt filter** : `MAX_MODEL_LEN - answer_budget(domain)` par sample (matches le `fits()` officiel)
- **On-demand loading** : les logprobs teacher sont chargés un par un pour éviter l'OOM RAM
- **KV-cache logprobs** : pour les prompts > 4096 tokens, forward en 2 phases (prompt KV cache + answer logits) pour éviter de matérialiser un tenseur logits géant

### Benchmark multi-domaines (`work/prepare_benchmark.py`)

Script de préparation d'un sous-ensemble stratifié du dataset officiel `dendriteholdings/ingot_dataset` :
- **Source** : Parquet HuggingFace, rev `6b1c916f`, split `chungus`
- **Filtre** : line `9b` (qwen35_9b) + domaines des `DOMAIN_SHARES`
- **Sampling** : ranking déterministe SHA256 (même algo que l'upstream `dataset.py._rank`)
- **Output** : `eval_benchmark.jsonl` (120 samples) + `eval_holdout.jsonl` (30 samples), proportionnel aux domain shares

Distribution (120 samples) :

| Domaine | Samples | % |
|---------|---------|---|
| function_calling | 21 | 17.5 |
| policy_tool_use | 15 | 12.5 |
| instruction_following | 12 | 10 |
| long_context | 12 | 10 |
| math | 11 | 9.2 |
| knowledge | 10 | 8.3 |
| reasoning | 9 | 7.5 |
| terminal | 9 | 7.5 |
| date_time | 6 | 5 |
| science_hard | 6 | 5 |
| swe | 6 | 5 |
| competitive_coding | 3 | 2.5 |

### Validation initiale : Self-eval (4 prompts builtin)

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

### Validation multi-domaines v1 (15 décembre, 78 samples)

Première version avec `MAX_PROMPT_TOKENS = 8192` (limite arbitraire).

42 samples skippés → **78 samples évalués sur 10 domaines**.
Domaines manquants : `swe` (0/6), `terminal` (0/9).
Genesis KL = 0.1028, self-eval delta = 0.0.

### Validation multi-domaines v2 (15 décembre, 117 samples)

Correction : remplacé la limite arbitraire de 8192 tokens par la logique officielle `MAX_MODEL_LEN (36864) - answer_budget(domain)`. Ajout d'un forward en 2 phases (KV cache + answer logits) pour les prompts longs.

**Résultat** : 117/120 samples passent le filtre (3 exclus par la limite officielle). **12 domaines couverts**.

**Self-eval (genesis vs genesis)** : delta = 0.0000000000 — confirmé sur 117 samples, 12 domaines.

**Genesis baseline** :

| Métrique | Valeur |
|----------|--------|
| **KL agrégé** | **0.1256** |
| Samples évalués | 117 / 120 |
| Domaines couverts | 12 / 12 |
| Self-eval delta | 0.0 exact |

Per-domain breakdown :

| Domaine | KL/token | Samples | Tokens |
|---------|----------|---------|--------|
| math | 0.0376 | 11 | 5632 |
| date_time | 0.0661 | 6 | 3072 |
| competitive_coding | 0.0675 | 3 | 1536 |
| reasoning | 0.0675 | 9 | 4608 |
| science_hard | 0.0759 | 6 | 3072 |
| instruction_following | 0.0815 | 12 | 6144 |
| long_context | 0.1138 | 12 | 5957 |
| function_calling | 0.1248 | 21 | 5457 |
| policy_tool_use | 0.1408 | 13 | 3300 |
| knowledge | 0.2077 | 10 | 5120 |
| swe | 0.2498 | 5 | 2316 |
| terminal | 0.2772 | 9 | 4017 |

### Analyse

- `terminal` (KL=0.2772) et `swe` (KL=0.2498) sont les domaines les plus difficiles — ce sont des prompts longs (13-32K tokens) avec des contextes de code
- `knowledge` (KL=0.2077) reste difficile
- `math` (KL=0.0376) et `reasoning` (KL=0.0675) sont les plus faciles
- L'écart avec l'officiel (0.1256 vs 0.0565) est dû au `max_answer=512` : les domaines difficiles (terminal, swe, knowledge) ont des KL élevés qui tirent la moyenne vers le haut
- Le benchmark v2 couvre désormais les 12 domaines et est **directement utilisable pour les comparaisons relatives**

### Hardware

- Benchmark initial (4 prompts) : Pod Lium `calm-lion-ae` (1×RTX 4090 24GB, $0.33/h), coût ~$0.13
- Benchmark v1 (78 samples) : Pod Lium `noble-eagle-90` (1×A6000 45GB, $0.67/h), coût ~$0.60
- Benchmark v2 (117 samples) + Exp 3 re-eval : Pod Lium `brave-shark-ac` (1×A6000 45GB, $0.67/h), coût ~$1.58

---

## Expérience 3 : End-to-End KL Training (single GPU)

**Date** : 14 décembre 2026 — **TERMINÉE**

### Hypothèse

Le training end-to-end avec la loss KL sur les logits finaux (la même métrique que l'évaluation officielle) est la seule approche qui peut améliorer un modèle déjà entraîné end-to-end. Contrairement aux approches locales (per-tensor, per-layer), le gradient traverse tout le modèle et peut préserver les corrélations inter-couches.

### Innovations techniques

1. **Progressive GPU offload loader** : reimplementation de `load_model()` qui déplace chaque composant sur GPU dès sa construction (embedding par chunks de 4096 lignes, PrismLinear un par un). Permet de charger un modèle 9B sur un noeud avec seulement 31 GB de RAM.

2. **Single-GPU training** : adaptation du pipeline upstream (conçu pour 8×A100 avec FSDP2) pour tourner sur 1 GPU :
   - Pas de FSDP2, pas de `dist.init_process_group()`
   - `frozen_as="exact"` (int8 codes + fp16 scales) au lieu de `"bf16"` pour les couches gelées
   - `torch.autocast("cuda", dtype=torch.bfloat16)` pour le mixed precision
   - Teacher chargé avec `device_map=device` (pas de copie CPU)
   - Adafactor au lieu d'AdamW (pas de momentum, ~50% moins de mémoire optimizer)

3. **Budget mémoire** (A6000 45 GB) :
   - Student (exact frozen + trainable self_attn) : 12.0 GB
   - Teacher (BF16) : 17.9 GB → total 29.9 GB
   - Peak avec activations : 38.8 GB / 45 GB

### Protocole

- **Modèle de base** : genesis GGUF
- **Trainable** : `full-attention` (self_attn seulement, 32 linears / 8 layers, 469.8M params latent)
- **Loss** : KL(teacher || student) sur les tokens de réponse
- **Optimizer** : Adafactor (3.7M scales séparés)
- **LR** : 0.01 (latent), 1e-5 (scales), 1e-4 (small), warmup 30 steps, cosine decay
- **Data** : 468 training + 32 held-out, max_seq=2048
- **Gradient** : checkpointing activé, grad_accum=4, clip=1.0

### Résultats — Run 1 (steps 0-115, pod expiré)

| Step | KL/token (train) | KL/token (held-out) | Top-1 | Codes moved | LR |
|------|------------------|--------------------:|-------|-------------|-----|
| 0 | — | 0.5953 | — | 0 | 0 |
| 5 | 0.6122 | — | 0.692 | 0 | 1.67e-3 |
| 10 | 0.5743 | — | 0.701 | 0 | 3.33e-3 |
| 15 | 0.5563 | — | 0.698 | 0 | 5.00e-3 |
| 20 | 0.4778 | **0.4279** | 0.720 | 2 | 6.67e-3 |
| 25 | 0.4324 | — | 0.732 | 190 | 8.33e-3 |
| 30 | 0.3737 | — | 0.747 | 5,638 | 1.00e-2 |
| 35 | 0.3673 | — | 0.752 | 21,833 | 9.99e-3 |
| 40 | 0.3772 | **0.3267** | 0.746 | 37,633 | 9.97e-3 |
| 45 | 0.3352 | — | 0.758 | 54,561 | 9.92e-3 |
| 50 | 0.3328 | — | 0.759 | 67,892 | 9.87e-3 |
| 55 | 0.2962 | — | 0.767 | 81,350 | 9.79e-3 |
| 60 | 0.3165 | **0.3086** | 0.763 | 100,452 | 9.70e-3 |
| 65 | 0.3195 | — | 0.763 | 119,051 | 9.59e-3 |
| 70 | 0.3339 | — | 0.755 | 136,727 | 9.47e-3 |
| 75 | 0.3250 | — | 0.767 | 153,293 | 9.33e-3 |
| 80 | 0.3193 | **0.2998** | 0.768 | 167,140 | 9.18e-3 |
| 85 | 0.2974 | — | 0.776 | 182,053 | 9.01e-3 |
| 90 | 0.3142 | — | 0.767 | 201,782 | 8.83e-3 |
| 95 | 0.3091 | — | 0.775 | 220,748 | 8.64e-3 |
| 100 | 0.3288 | **0.2949** | 0.761 | 237,115 | 8.43e-3 |
| 105 | 0.3192 | — | 0.763 | 253,098 | 8.21e-3 |
| 110 | 0.3089 | — | 0.767 | 270,654 | 7.99e-3 |
| 115 | 0.2920 | — | 0.773 | 285,445 | 7.75e-3 |

### Résultats — Run 2 (steps 100-300, repris depuis best.safetensors)

Resume validé : held-out KL au step 100 = 0.29477 (match le 0.2949 du run 1).

| Step | KL/token (train) | KL/token (held-out) | Top-1 | Codes moved |
|------|------------------|--------------------:|-------|-------------|
| 100 | — | 0.29477 | — | 0 (baseline) |
| 120 | 0.2887 | **0.29476** | 0.775 | 59 |
| 140 | 0.2904 | **0.29381** | 0.773 | 158 |
| 160 | 0.2838 | **0.29326** | 0.776 | 263 |
| 180 | 0.2882 | **0.29312** | 0.776 | 367 |
| 200 | 0.2810 | **0.29281** | 0.777 | 487 |
| 220 | 0.2804 | **0.29254** | 0.779 | 619 |
| 240 | 0.2838 | **0.29241** | 0.778 | 782 |
| 260 | 0.2808 | **0.29224** | 0.779 | 952 |
| 280 | 0.2855 | **0.29221** | 0.778 | 1,118 |
| 300 | 0.2814 | **0.29217** | 0.779 | 1,337 |

**Best held-out KL : 0.29217 au step 300 (vs 0.5953 baseline = -50.9%).**

Training complet (300 steps). Amélioration très marginale après step 100 (0.2949 → 0.2922, soit -0.9% relatif en 200 steps supplémentaires). La courbe est en plateau.

### Pack GGUF et Canonical Eval

Le delta (32 tenseurs codes + scales) a été packé en GGUF via `miner.ternary.pack` : round-trip vérifié (0 diffs entre delta et GGUF packé).

**Canonical eval (50 samples, 4 prompts builtin cyclés)** :

| Modèle | KL agrégé | Top-1 moyen |
|--------|-----------|-------------|
| King (genesis) | **0.053752** | 93.8% |
| Challenger (trained) | **0.054647** | 94.1% |
| Delta | **-0.000896** (-1.7%) | — |

**Verdict : le modèle entraîné est 1.7% PIRE que genesis sur la canonical eval.**

### Diagnostic

Le training a réduit massivement le KL *sur les données d'entraînement* (0.595 → 0.292, -51%) mais n'a **pas amélioré** le KL canonique. Causes identifiées :

1. **Couverture trop faible** : seuls 32 / 201 PrismLinear tenseurs ont été modifiés (8 couches full_attention × 4 projections). Les 169 tenseurs des 24 couches linear_attention sont restés inchangés. Le modèle a 8 couches full_attention et 24 couches linear_attention.

2. **Changements trop conservateurs** : même dans les tenseurs entraînés, seulement 0.03% des codes ont été flippés (1,337 / 4.19M par tenseur en moyenne).

3. **Overfitting possible** : le training data (`train_data.jsonl`, format prompt/answer) a une distribution différente des 4 prompts builtin de la canonical eval. Avec 468 samples de training et 300 steps × 4 grad_accum = 1200 iterations, chaque sample est vu ~2.6 fois.

4. **Évaluation trop pauvre** : seulement 4 prompts uniques dans la canonical eval (cyclés 12.5 fois). Trop peu pour une mesure fiable.

### Hardware

- **Run 1** : Pod Lium `cosmic-hawk-26` (1×A6000 45GB, $0.67/h), ~1h35m, coût ~$1.07
- **Run 2** : Pod Lium `swift-matrix-e7` (1×A6000 45GB, $0.67/h), ~1h + eval, coût ~$1.77
- **Total** : ~$2.84

### Checkpoints

- `work/e2e_run/best.safetensors` : step 300, 32 tensors delta, 1,337 codes moved (from resume baseline)
- `work/e2e_run/step-{50,100}.safetensors` : checkpoints intermédiaires

### Réévaluation sur benchmark multi-domaines v2 (P1, 15 décembre)

Le challenger de l'Exp 3 (best.safetensors packé en GGUF) a été réévalué sur le benchmark v2 (117 samples, 12 domaines, `--max-answer 512`).

| Modèle | KL globale |
|--------|-----------|
| Genesis (king) | **0.1256** |
| Exp 3 Challenger | **0.1229** |
| **Amélioration** | **2.1%** |

Per-domain :

| Domaine | Genesis | Challenger | Delta |
|---------|---------|------------|-------|
| terminal | 0.2772 | 0.2368 | **-14.6%** |
| math | 0.0376 | 0.0365 | -2.9% |
| swe | 0.2498 | 0.2437 | -2.4% |
| function_calling | 0.1248 | 0.1222 | -2.1% |
| reasoning | 0.0675 | 0.0663 | -1.8% |
| knowledge | 0.2077 | 0.2063 | -0.7% |
| policy_tool_use | 0.1408 | 0.1406 | -0.1% |
| science_hard | 0.0759 | 0.0766 | +0.9% |
| competitive_coding | 0.0675 | 0.0685 | +1.5% |
| instruction_following | 0.0815 | 0.0827 | +1.5% |
| date_time | 0.0661 | 0.0679 | +2.7% |
| long_context | 0.1138 | 0.1258 | **+10.5%** |

**Verdict** : Le challenger améliore la KL globale de 2.1%, **insuffisant pour le seuil de 3%** requis pour battre le king. Cependant, contrairement à l'ancienne canonical eval (4 prompts, -1.7% pire), le challenger est effectivement **meilleur que Genesis** quand on mesure sur le vrai protocole multi-domaines.

Les gains sont concentrés sur `terminal` (-14.6%) — un domaine non couvert par le training data. La principale régression est sur `long_context` (+10.5%). L'hypothèse : les 32 tenseurs entraînés (8 couches full_attention) améliorent surtout les couches qui contribuent le plus aux domaines proches des données d'entraînement, mais perturbent légèrement le traitement des prompts très longs.

---

## Expérience 4 : Re-quantization imatrix (Affine 9B)

**Date** : 16 décembre 2026 — **TERMINÉE**

### Hypothèse

Le genesis Affine 9B est un Q4_K_M "vanilla" (sans importance matrix) du premier teacher head. Re-quantifier le même teacher avec une importance matrix et/ou plus de bits par poids (en utilisant la marge mémoire de 382 MB) devrait produire un meilleur modèle.

### Protocole

1. Téléchargement du teacher BF16 GGUF (`Affine-9B-head-r000295-BF16.gguf`, 17.9 GB) et du genesis (5.6 GB) depuis HuggingFace
2. Calcul d'une importance matrix sur 120 benchmark samples (512 chunks, A6000 GPU)
3. Quantification avec `llama-quantize --imatrix` en plusieurs variantes
4. Conformage via `conform_gguf.py --plain` + validation

### Résultats — Perplexité (128 chunks, ctx=2048)

| Modèle | PPL | ± | BPW | Mémoire | Types |
|--------|-----|---|-----|---------|-------|
| **Genesis (Q4_K_M vanilla)** | **11.29** | 0.14 | 5.02 | 5618 MB | Q4_K + Q6_K |
| Q4_K_M + imatrix (même layout) | **11.26** | 0.14 | 5.02 | 5618 MB | Q4_K + Q6_K |
| target-5700 (Q5K/IQ4XS/Q6K) | 11.49 | 0.14 | 5.33 | 5966 MB | Q5_K + IQ4_XS + Q6_K |
| target-5700 (Q5K/Q4K/Q6K, no IQ) | 11.91 | 0.15 | 5.33 | 5966 MB | Q5_K + Q4_K + Q6_K |

### Diagnostic

1. **L'imatrix donne +0.3% PPL** quand les types par tenseur sont identiques au genesis. Amélioration réelle mais marginale.

2. **Plus de bits ≠ meilleure qualité** : les variantes à 5.33 BPW (6.2% plus de bits) sont **pires** que le genesis à 5.02 BPW. Le changement de types par tenseur (Q4_K → Q5_K pour certains, dégradation en IQ4_XS ou Q4_K pour d'autres) dégrade la qualité globale.

3. **Le layout Q4_K_M standard est optimal** pour cette architecture hybride (Qwen3.5 attention + Mamba linear_attention). Les heuristiques de llama.cpp (Q6_K pour attn_v et ffn_down, Q4_K pour le reste) sont bien adaptées.

4. **Vérification structurelle** : les 427 tenseurs du genesis et de notre Q4_K_M imatrix ont exactement les mêmes types GGML (0 différences). Seules les valeurs quantifiées diffèrent.

### Conclusion

**La re-quantization pure ne peut pas battre genesis de 3%.** Le genesis est un Q4_K_M compétent du même teacher head. Avec la même taille et le même layout, l'imatrix n'apporte que 0.3%. Les tentatives d'utiliser la marge mémoire (382 MB) sont contre-productives car elles perturbent le layout optimal.

### Hardware

- Pod Lium `zesty-matrix-a3` (1×A6000 45GB, $0.67/h)
- Temps total : ~1h (build + downloads + 3 quantizations + 4 PPL evals)
- Coût estimé : ~$0.70

---

## Conclusions

### Ce qui ne marche pas (et pourquoi)

| Approche | Problème fondamental | Compétition |
|----------|---------------------|-------------|
| Optimisation per-tensor (scale optim, greedy codes) | Détruit la compensation inter-couches | qwen35_9b.q2 |
| Optimisation per-layer (layerwise KD) | MSE hidden states ≠ KL e2e | qwen35_9b.q2 |
| Training e2e `full-attention` seulement | Ne modifie que 32/201 tenseurs | qwen35_9b.q2 |
| **Re-quantization imatrix** | **Le layout Q4_K_M est déjà optimal ; imatrix = +0.3% seulement** | **affine_9b.6gb** |
| **Re-quantization avec plus de bits** | **Changer les types par tenseur dégrade la qualité** | **affine_9b.6gb** |

### Ce qui fonctionne (framework)

1. **Pipeline quantization GGUF opérationnel** :
   - Téléchargement teacher/genesis depuis HuggingFace
   - Build llama.cpp, imatrix, quantize, conform, validate
   - Patch `conform_gguf.py` pour shapes 4D (llama.cpp récent vs genesis 2D)
   - Validation PASS sur `affine_9b.6gb` (99.43% de la limite mémoire)

2. **Le training end-to-end KL converge** (sur les données d'entraînement) :
   - 51% de réduction du KL train en 300 steps (Exp 3)
   - 2.1% d'amélioration sur le benchmark multi-domaines avec 32/201 tenseurs

3. **Benchmark canonique** : 117 samples, 12 domaines, reproduit le protocole officiel

### Stratégie pour battre genesis Affine 9B

La re-quantization ne suffit pas. Deux voies restent :

#### Voie 1 : Rotation du teacher (passive, $0)
- Le teacher tourne lun/jeu à 12:00 UTC
- Genesis = Q4_K_M du **premier** teacher head (r000295)
- Quand le teacher change, genesis aura un KL intrinsèquement plus élevé contre le nouveau teacher
- Notre Q4_K_M du **nouveau** teacher aura un avantage naturel
- **Action** : surveiller `schedule.json`, re-quantifier dès qu'un nouveau head apparaît

#### Voie 2 : Knowledge Distillation sur GGUF (active, ~$3-5)
- Fine-tuner les poids quantifiés pour minimiser KL(teacher || student)
- Différences vs l'ancien framework ternaire :
  - Plus besoin du format PQ2_0 — les types GGUF standard (Q4_K, Q6_K) sont plus expressifs
  - Le gradient à travers les poids quantifiés nécessite un STE adapté aux block quants
  - `conform_gguf.py` gère la conversion finale
- **Prérequis** : adapter `train_single_gpu.py` pour charger/entraîner des modèles GGUF au lieu de PrismLinear
- **Budget estimé** : A6000 1-2h pour le training, $0.67-1.34

### Leçons principales

> **Re-quantifier le même modèle au même taux de bits ne donne que ~0.3% d'amélioration.**
> Le genesis Q4_K_M est déjà un optimum local de la quantification standard.

> **Augmenter les bits par poids ne marche pas naïvement** : le changement de types GGML par tenseur
> dégrade la qualité plus que l'augmentation de bits ne l'améliore. Le layout Q4_K_M standard (Q4_K + Q6_K)
> est mieux adapté que les layouts mixtes (Q5_K + IQ4_XS ou Q5_K + Q4_K).

> **La rotation du teacher est la voie la plus simple** vers un avantage KL significatif.
> Chaque rotation donne un avantage structurel au challenger qui re-quantifie le nouveau teacher.

### Budget

| Poste | Coût |
|-------|------|
| Exp 1 (scale optim + greedy, eval pod) | ~$1.70 |
| Exp 2 (layerwise KD) | ~$1.00 |
| P0 (canonical benchmark, 4 prompts) | ~$0.13 |
| P0 (benchmark v1, 78 samples) | ~$0.60 |
| Exp 3 (e2e training, 2 pods) | ~$2.84 |
| P0+P1 (benchmark v2, 117 samples + Exp 3 re-eval) | ~$1.58 |
| **Exp 4 (imatrix quantization, Affine 9B)** | **~$0.70** |
| **Total dépensé** | **~$8.55** |
| **Solde Lium restant** | **~$5.80** |
