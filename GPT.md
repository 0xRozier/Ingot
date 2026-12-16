# GPT.md — Analyse technique et bilan Ingot SN97

**Derniere mise a jour : 16 decembre 2026, 15h UTC**
**Projet :** Ingot — Bittensor Subnet 97
**Depot :** https://github.com/0xRozier/Ingot

---

# 1. Synthese executive et bilan de rentabilite

## Etat de la competition

La competition Ingot SN97 a change de format le 15 decembre 2026. L'ancien format ternaire PQ2_0 (`qwen35_9b.q2`) est remplace par `affine_9b.6gb` : n'importe quelle quantification GGUF dans une limite de **6 GB memoire**.

Le teacher est desormais `Affine-9B-head`, un Qwen3.5-9B hybride (attention + Mamba/SSM) **rotatif** (lun/jeu 12:00 UTC). Le genesis est un Q4_K_M vanilla a 5.6 GB.

**En 2 jours, 8 kings ont ete couronnes**, reduisant le KL de 0.189 (genesis) a **0.01144** (Ingot-VIII), soit **-94%**.

**Rotation imminente** : un nouveau teacher head (r000303) sera actif le **17 dec 12:00 UTC** (~22h).

## Bilan honnete : pourquoi ce positionnement est difficile a rentabiliser

**Ce qu'on a depense** : ~$8.82 de GPU (sur $17 de credits Lium). Reste ~$6.

**Ce qu'on a obtenu** :
- Un pipeline de quantification fonctionnel (download, imatrix, quantize, conform, validate)
- Un benchmark canonique (117 samples, 12 domaines)
- La preuve que la re-quantification pure est un dead end (+0.3%)
- La preuve que le training e2e marche mais est insuffisant avec nos moyens (32/201 tenseurs, +2.1%)

**Ce qu'il faudrait pour etre competitif** :
- Les miners gagnants font du **QAT (Quantization-Aware Training)** intensif
- King VIII a un KL de 0.01144 — cela represente une reduction de 94% vs genesis
- Notre meilleure tentative (imatrix) : 0.3% d'amelioration
- L'ecart est de **~2 ordres de grandeur** entre ce qu'on sait faire et ce qui gagne
- Les miners ont probablement : multi-GPU (8xA100+), code QAT custom, des jours de compute
- Avec $6 sur un seul A6000 (~9h), reproduire ca est irrealiste

**La rotation du teacher** est notre seule fenetre d'opportunite realiste :
- Quand le teacher change, les kings existants perdent leur avantage (optimises pour l'ancien teacher)
- Une re-quantification rapide du nouveau teacher pourrait temporairement surpasser les kings
- Mais les bons miners re-entrainent en quelques heures — l'avantage serait tres ephemere
- Et il faudrait aussi avoir le pipeline de soumission pret (wallet, staking, etc.)

**Conclusion** : la competition est dominee par des miners avec beaucoup plus de compute et d'expertise en quantification. Notre budget restant ($6) ne permet pas de combler l'ecart. La seule strategie viable (rotation du teacher) donnerait un avantage temporaire de quelques heures au mieux.

---

# 2. Compétition actuelle : affine_9b.6gb

## Configuration

| Élément | Valeur |
|---|---|
| Compétition | `affine_9b.6gb` |
| Teacher | `dendriteholdings/Affine-9B-head` (rotatif, BF16, 17.9 GB) |
| Genesis | `Ingot-genesis-Affine-9B-6GB` (Q4_K_M, 5.6 GB) |
| Format | GGUF (n'importe quel type de quantification) |
| Limite mémoire | 6,000,000,000 bytes |
| Limite upload | 6,100,000,000 bytes |
| Architecture | Qwen3.5 hybride : 8 blocs full_attention + 24 blocs linear_attention (Mamba/SSM) |
| Marge KL | 3% meilleur que le king actuel |
| Draw size | 1,760 samples |
| Domaines | 12 (mêmes shares que qwen35_9b) |
| llama.cpp fork | `DendriteLabs/llama.cpp` (commit `40e2018`) |

## Rotation du teacher

Le teacher tourne les lundis et jeudis a 12:00 UTC, publie 24h a l'avance dans `schedule.json`.

| Head | Revision | Actif depuis | Statut |
|------|----------|-------------|--------|
| r000295 | `841d5c80` | 14 dec 14:28 UTC | **ACTIF** |
| r000303 | `30923a5c` | **17 dec 12:00 UTC** | UPCOMING (dans ~22h) |

Le genesis est le Q4_K_M du premier head (r000295). Quand r000303 s'active, le genesis reste le meme mais le KL sera mesure contre le nouveau teacher.

## Kings couronnes (teacher r000295)

| King | KL | Delta vs precedent | Miner (uid) |
|------|-----|----------------|-------------|
| Genesis | 0.189 | — | — |
| Ingot-I | 0.055 | -71% | 5DfQPFaiGnog... |
| Ingot-II | 0.049 | -10% | 5HH1TBmJNR1e... |
| Ingot-III | 0.036 | -26% | 5H3Rp9vZrCAe... |
| Ingot-IV | 0.032 | -12% | 5Gs3sgCcF37r... |
| Ingot-V | 0.016 | -50% | 5GroCEbTKS1L... |
| Ingot-VII | 0.012 | -22% | 5Dhg2kVNMNDg... |
| **Ingot-VIII** | **0.01144** | **-4.7%** | 5DUfsA1jEWGr... |

**Pour battre le king : KL < 0.01110.**

Note : 8 miners distincts en 2 jours. La competition est tres active.

---

# 3. Analyse des kings (structure GGUF)

## King VII — Ingot-VII-Affine-9B (KL = 0.012)

| Type | Tenseurs | Memoire | % du total |
|------|----------|---------|------------|
| Q6_K | 104 | 2067 MB | 34.5% |
| IQ4_XS | 46 | 1963 MB | 32.7% |
| Q5_K | 72 | 1731 MB | 28.8% |
| Q8_0 | 28 | 234 MB | 3.9% |
| F32 | 177 | 4 MB | 0.1% |
| **Total** | **427** | **5999 MB** | **99.98%** |

Compare au genesis (Q4_K 63% + Q6_K 31%), le king VII :
- **Maximise la memoire** : 5999/6000 MB utilises
- **Priorise les tenseurs SSM** : `ssm_out`, `ssm_beta`, `ssm_alpha` a Q8_0 dans ~12 blocs
- **Degrade les FFN et certaines attention** : IQ4_XS pour les blocs linear_attention
- **Maintient Q5_K/Q6_K** pour les blocs full_attention et les FFN importants

Pattern per-bloc (Mamba block) :
```
blk.N (linear_attention):
  ssm_out.weight    -> Q8_0 ou Q6_K  (haute precision)
  ssm_alpha.weight  -> Q8_0 ou Q6_K
  ssm_beta.weight   -> Q8_0 ou Q6_K
  attn_gate.weight  -> Q5_K ou IQ4_XS
  attn_qkv.weight   -> Q5_K ou IQ4_XS
  ffn_down.weight   -> IQ4_XS a Q6_K (variable)
  ffn_gate.weight   -> IQ4_XS a Q5_K
  ffn_up.weight     -> IQ4_XS a Q5_K
```

## Interpretation

Le KL a chute de 0.189 a 0.01144 (-94%). L'allocation de bits seule ne peut pas expliquer cette amelioration : notre Exp 4 a montre que le mixed-precision donne au mieux +0.3% de PPL, pas -94%.

**Les miners font du fine-tuning/QAT sur les poids quantifies.** Le mix de types est optimise apres le training pour maximiser la qualite dans le budget memoire.

## Ce que les miners gagnants font (estimation)

1. **Chargent le teacher** (BF16, ~18 GB safetensors disponibles sur HuggingFace)
2. **Appliquent du QAT** : fake quantization dans le forward pass + STE pour backprop
3. **Ou GPTQ** : optimisation colonne par colonne avec Hessian (1 passe, plus rapide)
4. **Allocation custom** : SSM tenseurs en haute precision (Q8_0), FFN en basse (IQ4_XS)
5. **Conforment** au format genesis via `conform_gguf.py`

Le code upstream (`miner/ternary/`) ne supporte que le format PQ2_0. Les miners ont leur propre code QAT pour les types GGUF standard (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS).

---

# 4. Historique des expériences

## Exp 1 — Scale Optim + Greedy Codes (ancienne compétition)

Résultat : KL 3.1× pire. L'optimisation per-tensor détruit les corrélations inter-couches.

## Exp 2 — Layerwise KD (ancienne compétition)

Résultat : KL 35% pire. La MSE layerwise ≠ KL end-to-end.

## Exp 3 — E2E KL Training partiel (ancienne compétition)

Pipeline single-GPU validé. 32/201 tenseurs entraînés, -51% KL train, +2.1% sur benchmark multi-domaines (insuffisant pour le seuil de 3%).

## Exp 4 — Re-quantization imatrix (affine_9b.6gb)

**Re-quantifier le teacher avec imatrix ne marche pas.**

| Modèle | PPL | BPW | Mémoire |
|--------|-----|-----|---------|
| Genesis (Q4_K_M vanilla) | 11.29 | 5.02 | 5618 MB |
| Q4_K_M + imatrix | 11.26 (-0.3%) | 5.02 | 5618 MB |
| target-5700 Q5K/IQ4XS/Q6K | 11.49 (+1.7%) | 5.33 | 5966 MB |
| target-5700 Q5K/Q4K/Q6K | 11.91 (+5.5%) | 5.33 | 5966 MB |

La re-quantification pure est un dead end.

---

# 5. Analyse de faisabilite : partir du king actuel

## Pourquoi c'est tente

- King VIII est deja a KL 0.01144 — les poids sont proches de l'optimum
- On pourrait dequantifier -> fine-tuner -> re-quantifier
- Le type allocation est prouve (SSM Q8_0, FFN IQ4_XS, attention Q5_K/Q6_K)

## Pourquoi ca ne marche probablement pas

1. **Marge trop faible** : il faut battre 0.01144 de 3%, soit KL < 0.01110. L'ecart est minuscule.
2. **Dequantification lossy** : GGUF Q4_K -> float -> re-quantifier ajoute du bruit. On part avec un handicap.
3. **Le king est deja optimise** : ses poids ont probablement ete entraines pendant des heures sur du gros hardware. Ameliorer ca avec 1-2h sur un A6000 est improbable.
4. **Pas de code QAT pour GGUF** : le repo upstream ne supporte que PQ2_0. Il faudrait ecrire un framework QAT from scratch pour les block quants (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS).

## Alternative : attendre la rotation du teacher

Le head r000303 s'active dans ~22h. A ce moment :
- Les kings I-VIII perdent leur avantage (optimises pour r000295)
- Une re-quantification du nouveau teacher pourrait etre temporairement competitive
- **Mais** : les miners serieux re-entrainent en quelques heures
- **Et** : on n'a pas de pipeline de soumission (wallet, staking, etc.)

## Conclusion strategique

Avec $6 de budget et pas de code QAT, les options realistes sont :

| Option | Cout | Probabilite de succes | Duree de l'avantage |
|--------|------|----------------------|---------------------|
| GPTQ + imatrix (teacher actuel) | ~$3-4 | Tres faible (<5%) | — |
| Re-quant rapide a la rotation | ~$1-2 | Faible (~15%) | Quelques heures |
| QAT from scratch | ~$5+ | Faible (~10%) | Dependant de la qualite |
| Ne rien faire | $0 | — | — |

Le rapport cout/benefice est mauvais dans tous les cas. Les credits Lium seraient mieux utilises sur une competition moins mature ou un autre projet.

---

# 6. Inventaire local

## Fichiers de travail (`work/`)

| Fichier | Description | Taille |
|---------|-------------|--------|
| `eval_benchmark.jsonl` | 120 samples benchmark, 12 domaines | 3.4 MB |
| `eval_holdout.jsonl` | 30 samples holdout | 1.8 MB |
| `calibration.txt` | Donnees calibration (120 segments) | 2.7 MB |
| `train_data.jsonl` | Donnees training (Exp 3) | 17 MB |
| `canonical_eval.py` | Script d'evaluation canonique | 25 KB |
| `prepare_benchmark.py` | Preparation benchmark | 7.9 KB |
| `imatrix_quant.sh` | Pipeline quantification imatrix | 4.3 KB |
| `check_schedule.py` | Verification schedule teacher | 1.5 KB |
| `download_models.py` | Telechargement modeles HF | 1 KB |
| `train_single_gpu.py` | Training e2e single GPU (Exp 3) | 23 KB |
| `e2e_run/best.safetensors` | Checkpoint Exp 3 (step 300) | local |

## Cache HuggingFace (metadata seulement)

Les GGUF (6 GB chacun) ne sont PAS telecharges localement :
- Kings I-VIII : metadata seulement (28 KB chacun)
- Teacher `Affine-9B-head` : config seulement (108 KB)
- Teacher GGUF `Affine-9B-head-r000295-GGUF` : non telecharge
- Genesis : non telecharge

## Modeles HuggingFace disponibles

| Modele | Format | Taille | Usage |
|--------|--------|--------|-------|
| `dendriteholdings/Affine-9B-head` (r000295) | Safetensors BF16 (4 shards) | ~18 GB | Teacher actuel |
| `dendriteholdings/Affine-9B-head` (r000303) | Safetensors BF16 | ~18 GB | Prochain teacher (17 dec) |
| `dendriteholdings/Affine-9B-head-r000295-GGUF` | GGUF BF16 | ~18 GB | Teacher GGUF |
| `dendriteholdings/Affine-9B-head-r000303-GGUF` | GGUF BF16 | ~18 GB | Prochain teacher GGUF |
| `dendriteholdings/Ingot-genesis-Affine-9B-6GB` | GGUF Q4_K_M | ~5.6 GB | Genesis (reference) |
| `dendriteholdings/Ingot-VIII-Affine-9B` | GGUF mixed types | ~6.0 GB | King actuel |

## Code upstream (ingot/)

| Composant | Chemin | Adapte pour affine_9b ? |
|-----------|--------|------------------------|
| Validation | `scripts/validate_model.py` | Oui |
| Conformage | `scripts/conform_gguf.py` | Oui (`--plain`) |
| Config | `chain.toml` | Oui |
| GGUF reader/writer | `src/common/gguf/` | Oui |
| Dequantification | `src/common/gguf/dequant.py` | Oui (tous types GGUF) |
| **Training** | `miner/ternary/` | **Non — PQ2_0 seulement** |

Le point bloquant technique est le training : `PrismLinear` ne gere que les codes ternaires {-1,0,1}. Pour les block quants (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS), il faudrait implementer un STE specifique a chaque format de quantification.

`work/prepare_benchmark.py`

# 7. Architecture du modele

```
Qwen3_5ForConditionalGeneration (multimodal, text-only pour la competition)

32 layers :
  - 24 linear_attention (Mamba/SSM) : blk.0,1,2, 4,5,6, 8,9,10, ...
  - 8 full_attention : blk.3, 7, 11, 15, 19, 23, 27, 31

hidden_size: 4096
intermediate_size: 12288
num_attention_heads: 16
num_key_value_heads: 4 (full_attention)
linear_num_key_heads: 16
linear_num_value_heads: 32
vocab_size: 248320
head_dim: 256
mamba_ssm_dtype: float32
```

Chaque linear_attention block contient :
- SSM projections (ssm_in, ssm_out, ssm_alpha, ssm_beta) — les plus sensibles a la quantification
- Attention gate + QKV
- FFN (gate, up, down)

Chaque full_attention block contient :
- Q, K, V projections (GQA: 16 heads, 4 KV heads)
- Output projection
- FFN (gate, up, down)

---

# 9. Reproductibilité

| Priorite | Action | Etat |
|---|---|---|
| ~~P0~~ | Benchmark canonique 117 samples | Done |
| ~~P1~~ | Reevaluer Exp 3 challenger | Done (+2.1%) |
| ~~Exp 1~~ | Scale optim + greedy codes | Done (KL 3.1x pire) |
| ~~Exp 2~~ | Layerwise KD | Done (KL 35% pire) |
| ~~Exp 3~~ | E2E KL training partiel | Done (+2.1%, insuffisant) |
| ~~Exp 4~~ | Re-quantization imatrix | Done (dead end, +0.3%) |
| ~~Exp 5~~ | Analyse king VII/VIII | Done (voir section 3) |
| **Decision** | Continuer ou arreter ? | **A decider** |

---

# 9. Budget

| Poste | Cout |
|-------|------|
| Exp 1 (scale optim + greedy) | ~$1.70 |
| Exp 2 (layerwise KD) | ~$1.00 |
| P0 (benchmarks) | ~$0.73 |
| Exp 3 (e2e training) | ~$2.84 |
| P1 (benchmark v2 + re-eval) | ~$1.58 |
| Exp 4 (imatrix quantization) | ~$0.97 |
| **Total depense** | **~$8.82** |
| **Solde Lium restant** | **~$6.02** |

---

# 10. Sources

Depot : https://github.com/0xRozier/Ingot

Fichiers de reference :
- `RESULTS.md` — Journal detaille des experiences
- `work/canonical_eval.py` — Benchmark canonique
- `work/prepare_benchmark.py` — Preparation des donnees
- `ingot/chain.toml` — Configuration de la competition
- `ingot/llms.txt` — Regles de la competition
- `ingot/scripts/conform_gguf.py` — Conformage des soumissions
- `ingot/scripts/validate_model.py` — Validation locale

King VIII (reference) : `dendriteholdings/Ingot-VIII-Affine-9B` (KL = 0.01144)
King VII : `dendriteholdings/Ingot-VII-Affine-9B` (KL = 0.012)
Teacher actuel : `dendriteholdings/Affine-9B-head` (rev `841d5c80`, head r000295)
Teacher suivant : `dendriteholdings/Affine-9B-head` (rev `30923a5c`, head r000303, actif 17 dec 12:00 UTC)
Genesis : `dendriteholdings/Ingot-genesis-Affine-9B-6GB`
llama.cpp fork : `DendriteLabs/llama.cpp` (commit `40e2018`)
