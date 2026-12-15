# Ingot Miner — Autonomous Mining System for SN97

## Objectif

Battre le roi actuel sur le subnet Bittensor Ingot (SN97) en produisant un modèle ternaire (PQ2_0 GGUF) dont le KL(teacher || miner) est au moins 3% meilleur.

- **Cible** : `qwen35_9b:q2`
- **Teacher** : `Qwen/Qwen3.5-9B` (BF16, ~18 GB)
- **Format** : GGUF PQ2_0 — codes {-1, 0, +1} + scales FP16 par groupe de 128 poids
- **Métrique** : KL divergence mesurée sur ~1760 samples couvrant 12 domaines NLP
- **Marge requise** : 3% de mieux que le roi (on vise 8% pour la sécurité)
- **Roi actuel** : KL = 0.0565 (genesis)

## Découverte clé

> **L'optimisation per-tensor/per-layer ne fonctionne pas sur un modèle déjà entraîné end-to-end.**
>
> Le genesis GGUF est le produit d'un training joint (8×A100, FSDP2). Les erreurs de quantization sont corrélées entre couches et se compensent partiellement. Toute optimisation indépendante par tenseur ou par groupe de couches **détruit ces patterns de compensation** et dégrade le KL global, même si les métriques locales (MSE par tenseur, hidden state MSE par couche) s'améliorent.

Voir `RESULTS.md` pour le détail des expériences.

## Stratégies testées

| Stratégie | Statut | Résultat | Verdict |
|-----------|--------|----------|---------|
| **Scale Optim** | Done | MSE/tenseur ↓ mais KL global ↑ 3x | Per-tensor, casse les corrélations |
| **Greedy Codes** | Done | 2.6M codes flippés, MSE ↓ mais KL ↑ 3x | Per-tensor, même problème |
| **Layerwise KD** | Done | 61k codes flippés, hidden state MSE ↓ mais KL ↑ 35% | Per-layer, ne capture pas les interactions end-to-end |
| **Gradient Train (full-attn)** | **Done** | Held-out KL -51%, mais canonical KL -1.7% (pire) | Couverture trop faible : 32/201 tenseurs (8/32 couches) |

## État actuel

Le framework de training single-GPU fonctionne (progressive loader, resume, pack, eval). Mais entraîner seulement les 8 couches full_attention (15.9% du modèle) n'est pas suffisant. Les gains ne se généralisent pas.

**Prochaine étape** : entraîner TOUTES les couches (`--train all`, 201 tenseurs) sur un GPU plus gros (A100 80 GB) ou avec optimizer offloading.

## Infrastructure single-GPU

Script : `work/train_single_gpu.py` + `work/canonical_eval.py`

- Progressive GPU offload loader : charge un modèle 9B sur 31 GB RAM + 45 GB VRAM
- Resume depuis checkpoint validé (reproductible)
- Export → Pack GGUF → Canonical eval : pipeline complet
- Adafactor + frozen_as="exact" : mémoire optimizer négligeable
- `torch.autocast` pour le mixed precision sans FSDP2

## Architecture

7 agents coordonnés par un event bus asyncio + SQLite :

```
Scout ──king_changed──> Data Agent ──data_ready──> Trainer
                                                      │
                                              training_complete
                                                      v
                                                 Evaluator
                                                      │
                                              submit_ready (si KL OK)
                                                      v
                                                 Submitter ──> Experiment Tracker
```

## Structure du projet

```
Ingot/
├── ingot/                       # git submodule DendriteLabs/ingot
├── config/miner.yaml            # Configuration principale
├── agents/                      # 7 agents
├── strategies/                  # scale_optim, greedy_codes, layerwise_kd, gradient_train
├── infra/                       # GPU cloud, SSH, cost tracking
├── db/                          # SQLite schema + store
├── work/                        # Scripts de lancement pod (gitignored sauf scripts clés)
├── daemon.py                    # Point d'entrée asyncio
└── cli.py                       # CLI manuelle
```

## Ce qui est fait

- [x] Structure complète du projet
- [x] Submodule `ingot` (DendriteLabs/ingot)
- [x] 7 agents avec event bus async et persistance SQLite
- [x] 4 stratégies de training + composite
- [x] Mapping exact des tenseurs GGUF ↔ HF (201 tenseurs, vérifié)
- [x] Rotation Hadamard et permutations intégrées
- [x] Téléchargement genesis GGUF + teacher BF16
- [x] Scale optim sur genesis (CPU, ~10 min)
- [x] Greedy codes sur genesis (CPU, vectorisé avec checkpoints)
- [x] Pack delta en GGUF + validation round-trip (identity test byte-identical)
- [x] Eval KL via eval_smoke.py sur pod GPU (2×A6000, Lium)
- [x] Layerwise KD rewrite (single-GPU memory efficient, A6000 45GB)
- [x] Quick eval script (single-GPU, séquentiel)
- [x] Infrastructure Lium (rsync, ssh, pod management)
- [x] Canonical benchmark (`work/canonical_eval.py`) avec progressive GPU loader
- [x] Single-GPU e2e training (`work/train_single_gpu.py`) avec progressive loader + resume
- [x] Training full-attention 300 steps : held-out KL -51%, canonical KL -1.7% (trop peu de couverture)
- [x] Pack GGUF + canonical eval pipeline complet

## Ce qu'il reste à faire

### Priorité 1 — Training all-layers (toutes les 201 PrismLinear)

- [ ] Ajouter optimizer CPU offload (move optimizer states to CPU during eval) OU louer A100 80 GB
- [ ] Lancer `--train all` ou `--train attention` (201 tenseurs au lieu de 32)
- [ ] Préparer dataset diversifié multi-domaine (12 domaines du validateur)
- [ ] Canonical eval avec les vrais samples du validateur (pas 4 prompts builtin)
- [ ] Évaluer sur 50+ samples diversifiés
- [ ] Soumettre si KL canonique < 0.0548 (3% mieux que genesis)

### Priorité 2 — Soumission

- [ ] Créer wallet Bittensor + register SN97
- [ ] Soumettre quand KL battu de 3%+

## Points critiques

- **Base Hadamard** : `fwht(w * signs, block)` pour toute reconstruction
- **Permutations de lignes** : gated-deltanet utilise `row_perm()` différent
- **Transforms** : norms = `1+w`, ssm_a = `-exp(A_log)`, conv avec dim supprimée
- **Dedup = hash** : tout changement byte-level passe
- **Inter-layer cancellation** : le genesis est un optimum local difficile à améliorer par optimisation locale

## Commandes utiles

```bash
# Scale optim (CPU, local)
python cli.py run-strategy scale_optim --base-gguf models/genesis/Ingot-genesis-9B-Q2.gguf

# Greedy codes (CPU, local)
python cli.py run-strategy greedy_codes --base-gguf models/genesis/Ingot-genesis-9B-Q2.gguf

# Layerwise KD (GPU pod, A6000 45GB+)
python work/run_layerwise_kd.py --gguf models/genesis/Ingot-genesis-9B-Q2.gguf \
    --teacher /path/to/teacher --data work/train_data.jsonl --max-seq 1024 --layers-per-pass 2

# Quick eval (single GPU, séquentiel)
python work/quick_eval.py --challenger model.gguf --king genesis.gguf \
    --teacher /path/to/teacher --data work/train_data.jsonl

# Lium pod management
lium ls --gpu A100 --count 1
lium up <node-id> --ttl 8h
lium exec <pod-id> 'nvidia-smi'
lium rm <pod-id>
```

## Téléchargement des modèles

```python
from huggingface_hub import snapshot_download

# Genesis GGUF (~2.4 GB)
snapshot_download(
    "dendriteholdings/Ingot-genesis-9B-Q2",
    revision="d3e7f1e9d3bb23e8946cbacb723ae309326c6973",
    local_dir="models/genesis",
)

# Teacher BF16 (~18 GB)
snapshot_download(
    "Qwen/Qwen3.5-9B",
    revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    local_dir="models/teacher",
    ignore_patterns=["*.bin", "*.gguf"],
)
```
