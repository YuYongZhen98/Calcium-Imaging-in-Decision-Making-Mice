# AI-ready Neuron Dataset Pipeline

A 4-step processing pipeline for calcium imaging `.mat` data: time truncation → frame rate alignment → cell selection → model-ready merge. Plus 4 experiment scripts for multi-model evaluation.

## Requirements

```bash
pip install numpy scipy torch scikit-learn matplotlib pandas tqdm
```

## Directory Structure

```
main/
├── 1_truncate_time_mat.py                # Step 1: Time truncation
├── 2_frame_alignment_mat.py              # Step 2: Frame rate alignment
├── 3_frame_alignment_cut_mat.py          # Step 3: Cell selection
├── 4_model_ready_mat.py                  # Step 4: Cross-dataset merge
├── 1_truncate_time_experiment.py         # Exp 1: Time window comparison (MLP)
├── 2_frame_alignment_experiment.py       # Exp 2: Alignment method comparison (MLP)
├── 3_frame_alignment_cut_experiment.py   # Exp 3: Cell count comparison (MLP)
├── 4_frame_alignment_cut_model_experiment.py  # Exp 4: Full model comparison (6 DL + SVM)
├── 01_truncate/                          # Step 1 output
├── 02_alignment/                         # Step 2 output
├── 03_cutcell/                           # Step 3 output
├── 04_model_ready/                       # Step 4 output
└── model_experiment_results/             # Experiment outputs (per seed)
```

## Execution Order

```bash
cd main/

# ---- Data Processing Pipeline ----
python 1_truncate_time_mat.py
python 2_frame_alignment_mat.py
python 3_frame_alignment_cut_mat.py
python 4_model_ready_mat.py

# ---- Experiments (after pipeline completes) ----
python 1_truncate_time_experiment.py
python 2_frame_alignment_experiment.py
python 3_frame_alignment_cut_experiment.py
python 4_frame_alignment_cut_model_experiment.py
```

---

## Step-by-Step Details

### Step 1 — Time Truncation

```bash
python 1_truncate_time_mat.py                 # default 2.5s window
python 1_truncate_time_mat.py --duration 2.0  # 2.0s window
python 1_truncate_time_mat.py --start 0.5 --duration 2.0  # 0.5s–2.5s
```

### Step 2 — Frame Rate Alignment

```bash
python 2_frame_alignment_mat.py                 # default 2.5s → 137 frames
python 2_frame_alignment_mat.py --duration 2.0  # 2.0s → 110 frames
```

### Step 3 — Cell Selection

```bash
python 3_frame_alignment_cut_mat.py                           # default t_200
python 3_frame_alignment_cut_mat.py --target-cells 69 114 200
python 3_frame_alignment_cut_mat.py --duration 2.0 --target-cells 69 110
```

All requested targets are written into the same output file (e.g. `Sess1_cutcell.mat` contains `t_69`, `t_114`, `t_200` together).

### Step 4 — Cross-Dataset Merge

```bash
python 4_model_ready_mat.py                          # default t_200
python 4_model_ready_mat.py --groups t_69 t_114 t_200
python 4_model_ready_mat.py --duration 2.0 --groups t_69 t_114
python 4_model_ready_mat.py --output ./model_ready_mat_dataset
```

Step 4 produces flat `.mat` files (`./04_model_ready/{group}_merged.mat`) with only two top-level variables: `Neuron_data` (trials × neurons × frames) and `Labels` — no group-name wrapper struct.

---

## Experiment Details

All experiments share: **10-fold CV + 8:2 held-out test**, **10 random seeds** (`[42, 123, 7, 2024, 999, 2025, 314, 2718, 1618, 8888]`). Results saved under `./model_experiment_results/{experiment}/seed_{N}/`.

### Experiment 1 — Time Window Comparison

```bash
python 1_truncate_time_experiment.py --duration 2.5
```

### Experiment 2 — Alignment Method Comparison

```bash
python 2_frame_alignment_experiment.py --duration 2.5
```

### Experiment 3 — Cell Count Comparison

```bash
python 3_frame_alignment_cut_experiment.py --duration 2.5
```

### Experiment 4 — Full Model Comparison

```bash
python 4_frame_alignment_cut_model_experiment.py --group t_200
python 4_frame_alignment_cut_model_experiment.py   # interactive
```

**Common config**: `lr=1e-4`, `weight_decay=1e-4`, `dropout=0.3`, `num_epochs=100`, `n_folds=10`, `test_ratio=0.2`.

---

## Data Flow Overview

```
Raw data (../data/02_compact_label_data/)
    │
    ▼ ① Time truncation (window × Frame_rate)
01_truncate/{dataset}_{2_5}/
    │
    ▼ ② Frame alignment (linear interpolation → 8_32kHz frames)
02_alignment/{dataset}_{2_5}/
    │
    ▼ ③ Cell selection (variance ranking → zero-pad to target)
03_cutcell/{dataset}_{2_5}/
    │
    ▼ ④ Cross-dataset merge + Padding
04_model_ready/{group}_merged.mat
    │
    ▼ Experiments
Exp 1: 01_truncate/  → MLP                  → time window comparison
Exp 2: 02_alignment/ → MLP                  → alignment method comparison
Exp 3: 03_cutcell/   → MLP                  → cell count comparison
Exp 4: 04_model_ready/ → 6 DL models + SVM  → full architecture comparison
```

---

## Data Conventions

- Steps must run in order: ① → ② → ③ → ④
- Only Step 1's `--duration` affects frame calculation; Steps 2–4 use it only for directory selection
- Step 3 defaults to `--target-cells 200`; Step 4 defaults to `--groups t_200`
- Step 3 writes all targets into one `cutcell.mat`; Step 4 emits one `*_merged.mat` per group
- Experiment 4 reads flat `.mat` (no struct wrapper); `labels.ndim > 1` → `labels[:, 0]`
- Experiments 1–3: DataLoader-based CPU/GPU training; Experiment 4: manual GPU batching

---

## Model Architecture Reference (Experiment 4)

All deep learning models share a **multi-task design** (`MultiTaskMLP`, `MultiTaskTempCNN`, etc.) with:

- **Input projection**: 1×1 Conv1d (or Linear for MLP) per task → `hidden_sizes[0]` channels
- **Shared backbone**: model-specific temporal/dense layers
- **AttentionPooling**: `LayerNorm → Linear → Softmax → weighted sum` over time dimension
- **Shared MLP head**: `Linear → BN → LeakyReLU → Dropout` (2–3 layers)
- **Task-specific heads**: `Linear(hidden_sizes[-1], n_classes)` per task
- **Activation**: LeakyReLU (negative slope 0.01)
- **Regularization**: BatchNorm + Dropout(0.3) + weight_decay(1e-4) + gradient clipping(max_norm=1.0)

### MLP

```
Input (neurons × frames, flattened)
  → InputProj: Linear → BN → LeakyReLU → Dropout
  → Shared MLP: [1024→512→256] with BN+LeakyReLU+Dropout
  → Task Head: Linear(256, n_classes)
```

### TempCNN

```
Input (neurons, frames) as 1D signal per neuron
  → InputProj: Conv1d(1→256, k=1) → BN → LeakyReLU → Dropout
  → 6× Dilated Conv1d blocks: [d=1,2,4,8,16,32], k=3, causal padding
  → AttentionPooling over time
  → Shared MLP: [256→256→128→64] → Task Head
```

### TCN

```
Input (neurons, frames)
  → InputProj: Conv1d(1→256, k=1) → BN → LeakyReLU → Dropout
  → 6 TemporalBlocks: Conv1d with dilation 2^i, residual connections
    Each block: Conv1d → BN → LeakyReLU → Dropout × 2 + residual
  → AttentionPooling over time
  → Shared MLP: [256→256→128→64] → Task Head
```

### BiLSTM / BiGRU

```
Input (neurons, frames)
  → InputProj: Conv1d(1→256, k=1) → BN → LeakyReLU → Dropout
  → 2-layer Bidirectional LSTM/GRU (hidden=256, proj→256)
  → AttentionPooling over time
  → Shared MLP: [256→256→128→64] → Task Head
```

### Transformer

```
Input (neurons, frames)
  → InputProj: Conv1d(1→256, k=1) → BN → LeakyReLU → Dropout
  → PositionalEncoding (sin/cos, max_len=500)
  → TransformerEncoder: 4 layers × 8 heads, dim_feedforward=512, GELU
  → AttentionPooling over time
  → Shared MLP: [256→256→128→64] → Task Head
```

### SVM

```
Flatten (trials × neurons × frames → trials × (neurons·frames))
  → StandardScaler
  → PCA (300 components, if input_dim > 300)
  → SVC (C=1.0, kernel=rbf, gamma='scale')
```

### AttentionPooling (shared by all DL models)

```python
class AttentionPooling(nn.Module):
    # LayerNorm → Linear(dim, 1) → Softmax over time → weighted sum
    # Output: (batch, dim) — a fixed-length representation
```
