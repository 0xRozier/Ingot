# Ingot Miner — Autonomous Mining System for SN97

## Objectif

Battre le roi actuel sur le subnet Bittensor Ingot (SN97) en produisant un modèle ternaire (PQ2_0 GGUF) dont le KL(teacher || miner) est au moins 3% meilleur.

- **Cible** : `qwen35_9b:q2`
- **Teacher** : `Qwen/Qwen3.5-9B` (BF16, ~18 GB)
- **Format** : GGUF PQ2_0 — codes {-1, 0, +1} + scales FP16 par groupe de 128 poids
- **Métrique** : KL divergence mesurée sur ~1760 samples couvrant 12 domaines NLP
- **Marge requise** : 3% de mieux que le roi (on vise 8% pour la sécurité)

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

**Orchestrator** : machine d'état `SCOUT → DATA → TRAIN → EVAL → SUBMIT → WAIT`.

## 4 stratégies de training

| Stratégie | Principe | Temps | Hardware |
|-----------|----------|-------|----------|
| **Scale Optim** | `s* = (c^T @ w_rotated) / (c^T @ c)` — solution fermée, zéro training | ~10 min | CPU |
| **Greedy Codes** | Flip les codes avec la plus grande erreur, re-optimise les scales | 1-2h | 1 GPU |
| **Layerwise KD** | Distillation couche par couche (groupes de 4), évite le vanishing gradient | 4-8h | 8 GPU |
| **Gradient Train** | Training end-to-end amélioré avec flip regularization, rollback, per-layer LR | 2-6h | 8 GPU |

**Pipeline par défaut** : scale_optim → greedy_codes → scale_optim → layerwise_kd → scale_optim

## Structure du projet

```
ingot-miner/
├── ingot/                       # git submodule DendriteLabs/ingot
├── config/miner.yaml            # Configuration principale
├── agents/                      # 7 agents (orchestrator, scout, data, trainer, evaluator, submitter, tracker)
├── strategies/                  # 4 stratégies + composite + base interface
├── infra/                       # GPU cloud (RunPod/Lambda), SSH, cost tracking
├── db/                          # SQLite schema + store
├── daemon.py                    # Point d'entrée asyncio
└── cli.py                       # CLI manuelle (status, check-king, run-strategy, submit)
```

## Ce qui est fait

- [x] Structure complète du projet (22 fichiers)
- [x] Submodule `ingot` (DendriteLabs/ingot)
- [x] 7 agents avec event bus async et persistance SQLite
- [x] 4 stratégies de training + composite
- [x] Mapping exact des tenseurs GGUF ↔ HF via `linear_map()` upstream
- [x] Rotation Hadamard et permutations de lignes correctement intégrées
- [x] Infrastructure cloud (RunPod/Lambda API, SSH runner, cost tracker)
- [x] CLI avec commandes manuelles
- [x] DB schema (experiments, king_history, submissions, agent_state)

## Ce qu'il reste à faire

### Priorité 1 — Validation locale (sans GPU, sans registration)

- [ ] **Télécharger les modèles** :
  - Genesis GGUF : `dendriteholdings/Ingot-genesis-9B-Q2` (rev `d3e7f1e`)
  - Teacher BF16 : `Qwen/Qwen3.5-9B` (rev `c202236`)
- [ ] **Tester scale_optim** sur le genesis GGUF → vérifier que l'erreur de reconstruction diminue
- [ ] **Pack le delta** dans un GGUF avec `miner.ternary.pack`
- [ ] **Valider** avec `ingot check-model --family qwen35_9b --quant q2`
- [ ] **Mesurer le KL** localement : charger student + teacher, tirer des samples du corpus eval, calculer KL(teacher || student)

### Priorité 2 — Stratégies GPU

- [ ] Tester greedy_codes sur le genesis (1 GPU)
- [ ] Tester layerwise_kd (8 GPU)
- [ ] Tester gradient_train amélioré (8 GPU)
- [ ] Mesurer le KL après chaque étape du pipeline composite

### Priorité 3 — Soumission

- [ ] Créer un wallet Bittensor (coldkey/hotkey)
- [ ] Register sur SN97 (burn TAO)
- [ ] Configurer les API keys (RunPod, etc.) dans `.env`
- [ ] Soumettre quand le KL est 8%+ meilleur que le roi

### Priorité 4 — Automatisation

- [ ] Activer `gpu.auto_provision: true` une fois les stratégies validées
- [ ] Lancer `daemon.py` en mode autonome
- [ ] Monitorer via `cli.py status`

## Évaluation locale (sans registration)

Tout est reproductible en local — la registration n'est nécessaire que pour soumettre :

1. Le corpus eval est public sur HuggingFace (`dendriteholdings/ingot_dataset`)
2. Le teacher est public (`Qwen/Qwen3.5-9B` à revision fixée)
3. La métrique est `KL(teacher || student)` sur les answer tokens
4. Les outils upstream (`teacher_data --draw`, `weak_spots`, `numerics_check`) fonctionnent sans registration

## Points critiques

- **Base Hadamard** : toute reconstruction transforme le teacher avec `fwht(w * signs, block)`
- **Permutations de lignes** : les couches gated-deltanet utilisent un ordre de têtes différent (`row_perm()`)
- **Transforms small tensors** : norms = `1+w`, ssm_a = `-exp(A_log)`, conv avec dim supprimée
- **Dedup = hash** : tout changement byte-level passe
- **1 hotkey = 1 soumission** : ne soumettre que quand la confiance est haute

## Commandes utiles

```bash
# Lancer le daemon complet
python daemon.py

# Vérifier le statut
python cli.py status

# Surveiller le roi
python cli.py check-king

# Lancer une stratégie manuellement
python cli.py run-strategy scale_optim --base-gguf models/genesis/Ingot-genesis-9B-Q2.gguf

# Lister les expériences
python cli.py experiments --status completed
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
