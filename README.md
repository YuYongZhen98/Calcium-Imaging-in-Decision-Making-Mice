# Calcium Imaging in Auditory Decision-Making Mice

## Overview

This repository provides calcium-imaging datasets and a processing/modeling pipeline for studying auditory frequency categorization in mouse auditory cortex. It includes full task and passive-listening recordings, compact trial-labeled session files, model-ready tensors, and scripts for preprocessing and model comparison.


## Repository structure

```text
.
|-- README.md
|-- data/
|   |-- README.md
|   |-- 01_full_session_data/
|   |-- 02_compact_label_data/
|   `-- 03_model_ready_tensors/
|-- main/
|   |-- readme.md
|   |-- 1_truncate_time_mat.py
|   |-- 2_frame_alignment_mat.py
|   |-- 3_frame_alignment_cut_mat.py
|   |-- 4_model_ready_mat.py
|   |-- 1_truncate_time_experiment.py
|   |-- 2_frame_alignment_experiment.py
|   |-- 3_frame_alignment_cut_experiment.py
|   `-- 4_frame_alignment_cut_model_experiment.py
|-- .gitattributes
`-- .gitignore
```

- See [`data/README.md`](data/README.md) for complete variable definitions and data-format notes.
- See [`main/README.md`](main/README.md) for detailed script and model descriptions.

## Data overview

The data are organized into three processing levels:

```text
01_full_session_data
        |
        v
02_compact_label_data
        |
        v
03_model_ready_tensors
```

### Frequency contexts

| Context | Sessions | Tone range | Category boundary | Imaging rate |
| --- | ---: | ---: | ---: | --- |
| `4_16kHz` | 12 | 4-16 kHz | 8 kHz | 28 Hz |
| `7_28kHz` | 12 | 7-28 kHz | 14 kHz | 28 Hz |
| `8_32kHz` | 21 | 8-32 kHz | 16 kHz | 55 Hz in Sessions 1-19; 28 Hz in Sessions 20-21 |

All neural arrays use `[trial, ROI/neuron, frame]` dimension order.

### 1. Full session data

`data/01_full_session_data` contains active-task and passive-listening files:

```text
SessN_data_save.mat
Passive_SessN_data_save.mat
```

Active-task files include:

- `data_aligned`: tone-aligned calcium signal in `DeltaF/F0 x 100`;
- `SpikeAligned`: nonnegative deconvolved activity estimate;
- `behavResults`: stimulus, category, choice, lick, reward, and controller fields;
- `frame_rate` and `start_frame`: imaging timing metadata.

Passive files include `SelectData`, `nnspike`, `SelectSArray`, and `frame_rate`. Full-session files use MATLAB v7.3 format.

### 2. Compact labeled session data

`data/02_compact_label_data` contains one `SessN_extract_data.mat` file per active-task session. Each file contains:

| Variable | Description |
| --- | --- |
| `Neuron_data` | Tone-aligned calcium signal, `[trial, ROI, frame]`. |
| `Labels` | Three columns: frequency category, choice, and outcome. |
| `Stim_toneFreq` | Trial-level tone frequency in Hz. |
| `Frame_rate` | Imaging rate in Hz. |
| `Start_frame` | One-based MATLAB frame number corresponding to tone onset. |
| `lick_time_aligned` | Response time in ms, with tone onset at 1,000 ms; `0` means no response. |
| `reward_time_aligned` | Reward time on the same clock; `0` means no reward. |

`Labels` uses the following coding:

| Column | Meaning | Codes |
| ---: | --- | --- |
| 1 | Frequency category | `0` = low; `1` = high |
| 2 | Choice | `0` = left; `1` = right; `2` = no response |
| 3 | Outcome | `0` = responded but unrewarded; `1` = rewarded; `2` = no response |

### 3. Model-ready tensor

`data/03_model_ready_tensors/t_200_merged.mat` contains:

| Variable | Type and shape | Description |
| --- | --- | --- |
| `Neuron_data` | `single [9898, 200, 137]` | Merged model input in `[trial, neuron, frame]` order. |
| `Labels` | `int64 [1, 9898]` | Binary frequency-category label: `0` = low; `1` = high. |


## Installation

Python 3.9 or later is recommended. Install the required packages with:

```bash
pip install numpy scipy h5py torch scikit-learn matplotlib pandas tqdm
```

Experiment 4 requires an NVIDIA GPU, a CUDA-compatible driver, and a CUDA-enabled PyTorch installation. The other scripts can select CPU or GPU according to availability.

## Processing pipeline

Run commands from the `main/` directory. The default 2.5-s workflow is:

```bash
cd main

python 1_truncate_time_mat.py
python 2_frame_alignment_mat.py
python 3_frame_alignment_cut_mat.py 
python 4_model_ready_mat.py
```


| Step | Script | Input | Output | Purpose |
| ---: | --- | --- | --- | --- |
| 1 | `1_truncate_time_mat.py` | `../data/02_compact_label_data/` | `01_truncate/` | Extract a fixed temporal window; default is 1.0-3.5 s (2.5 s). |
| 2 | `2_frame_alignment_mat.py` | `01_truncate/` | `02_alignment/` | Align frame counts across frequency contexts. For 2.5 s, the target is 137 frames. |
| 3 | `3_frame_alignment_cut_mat.py` | `02_alignment/` | `03_cutcell/` | Select/pad neural dimensions to requested target cell counts. |
| 4 | `4_model_ready_mat.py` | `03_cutcell/` | `04_model_ready/` | Merge contexts and write flat model-ready MAT files. |



## Experiment scripts

| Script | Comparison | Input |
| --- | --- | --- |
| `1_truncate_time_experiment.py` | Temporal-window comparison using an MLP | Pre-generated `01_truncate/` duration folders |
| `2_frame_alignment_experiment.py` | Baseline versus frame-aligned data for the `4_16kHz` and `7_28kHz` datasets using an MLP | `02_alignment/` |
| `3_frame_alignment_cut_experiment.py` | Neuron-count comparison using an MLP | `03_cutcell/` |
| `4_frame_alignment_cut_model_experiment.py` | MLP, TempCNN, TCN, BiLSTM, BiGRU, Transformer, and SVM comparison | `04_model_ready/` |



## Important usage notes

- Use NaN-aware statistics with full and compact neural arrays.
- Detailed behavioral fields and timing metadata are available only in the full or compact data.
- The model-ready tensor uses zero padding to standardize neural dimensions.



