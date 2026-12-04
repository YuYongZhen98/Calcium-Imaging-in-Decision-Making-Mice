# Auditory Frequency Categorization Calcium-Imaging Data

## Overview

This directory contains two-photon calcium-imaging data from mouse auditory cortex during an auditory frequency-categorization task. The data are provided at three processing levels:

```text
01_full_session_data
        |
        v
02_compact_label_data
        |
        v
03_model_ready_tensors
```

## Directory structure

```text
data/
|-- README.md
|-- 01_full_session_data/
|   |-- 4_16kHz/
|   |-- 7_28kHz/
|   `-- 8_32kHz/
|-- 02_compact_label_data/
|   |-- 4_16kHz/
|   |-- 7_28kHz/
|   `-- 8_32kHz/
`-- 03_model_ready_tensors/
    `-- t_200_merged.mat
```

## Frequency contexts

| Context | Sessions | Tone range | Category boundary | Imaging rate |
| --- | ---: | ---: | ---: | --- |
| `4_16kHz` | 12 | 4-16 kHz | 8 kHz | 28 Hz |
| `7_28kHz` | 12 | 7-28 kHz | 14 kHz | 28 Hz |
| `8_32kHz` | 21 | 8-32 kHz | 16 kHz | 55 Hz in Sessions 1-19; 28 Hz in Sessions 20-21 |

Imaging arrays use the dimension order `[trial, ROI/neuron, frame]`.

## 1. Full session data

`01_full_session_data` contains active-task and passive-listening files for each imaging session:

```text
SessN_data_save.mat          active categorization session
Passive_SessN_data_save.mat passive-listening session
```

The full-session files use MATLAB v7.3 format. All imaging arrays use `[trial, ROI, frame]` ordering.

### Active-task top-level variables

| Variable | Type and shape | Description |
| --- | --- | --- |
| `data_aligned` | `double [trial, ROI, frame]` | Calcium signal aligned to tone onset, expressed as percentage fluorescence change: `DeltaF/F0 (%) = (F - F0) / F0 x 100`. Shorter trials may be padded with `NaN`. |
| `SpikeAligned` | `double`, same shape as `data_aligned` | Nonnegative deconvolved activity estimate derived from the calcium signal. It is an estimate, not an integer spike count. |
| `behavResults` | scalar structure | Trial-level stimulus, choice, lick, reward, timing, and behavioral-controller fields. |
| `frame_rate` | scalar `double` | Imaging acquisition rate in Hz. |
| `start_frame` | scalar `double` | One-based MATLAB frame index corresponding to tone onset. It is normally 55 for 55-Hz recordings and 28 for 28-Hz recordings. |

### Fields in `behavResults`

Unless stated otherwise, time fields are in milliseconds on the behavioral-controller trial clock. Many controller fields are saved automatically even when the corresponding function was not used.

| Field | Description |
| --- | --- |
| `Time_stimOnset` | Measured tone-onset time within the trial. |
| `Setted_TimeOnset` | Planned or backup copy of the tone-onset time; it closely tracks `Time_stimOnset`. |
| `Stim_toneFreq` | Tone frequency in Hz. |
| `Trial_Type` | Frequency category: `0` = low; `1` = high. |
| `Action_choice` | Choice: `0` = left; `1` = right; `2` = no response. |
| `Time_answer` | Response time; `0` indicates no response. |
| `Time_reward` | Reward time; `0` indicates no reward. |
| `Action_lickTimeLeft` | Space-padded character matrix with one row per trial. Each row is a vertical-bar-delimited list of left-lick times; a delimiter-only row means no left lick. |
| `Action_lickTimeRight` | Same representation as `Action_lickTimeLeft`, for right licks. |
| `Action_numLickLeft` | Number of recorded left licks in the trial. |
| `Action_numLickRight` | Number of recorded right licks in the trial. |
| `stimDuration` | Programmed tone duration; 300 ms in these files. |
| `Stim_Type` | Character label for stimulus type, normally `randompureTone`. |
| `Stim_setVolume` | Controller-specific output-amplitude setting. |
| `Stim_toneIntensity` | Unused/legacy intensity field. It remains `0`; this does not mean 0 dB SPL. |
| `Time_trialStart` | Character matrix containing one trial-start timestamp per row. |
| `Trial_inds` | Stored sequential trial-index vector from the behavioral logger. |
| `Trial_Num` | Controller trial counter. It matches `Trial_inds` in most sessions but may reset, omit entries, or differ in length. |
| `Trial_isProbeTrial` | Binary probe flag. `1` marks 16-kHz trials in Sessions 9, 15, 17, and 19 of `8_32kHz`; it is `0` elsewhere. |
| `Trial_isOptoProbeTrial` | Automatically saved optogenetic probe-trial flag; all values remain at the default `0`. |
| `Trial_isOptoTraingTrial` | Automatically saved optogenetic training-trial flag;  all values are `0`. |
| `Time_optoStimOnset` | Automatically saved optogenetic-stimulation onset field; all values are `0`. |
| `Time_optoStimOffTime` | Automatically saved optogenetic-stimulation offset field; all stored values are `0`, so no offset times are recorded. |
| `Trial_isRandRGiven` | utomatically saved behavioral-controller field likely intended to indicate whether a random or free reward was delivered on a trial. It is absent from 2 of the 21 `8_32kHz` files and remains at the default value `0` wherever present; therefore, no random-reward trials are marked in the deposited data. |
| `isActiveReward` | Automatically saved controller flag associated with an `ActiveReward` mode or setting. It remains at the default value `0` in all deposited files. |
| `isRewardIgnore` | Special reward-handling flag. It is `1` for 16 probe trials in `8_32kHz/Sess19` and `0` elsewhere; `1` does not necessarily mean no reward was delivered. |
| `ManWater_choice` | Automatically saved field associated with manually delivered water. A value of `0` indicates that no event was recorded. |
| `Trial_GPeriod` | Automatically saved controller parameter named `GPeriod`. It remains `0`; its exact meaning is not documented. |

### Passive-listening variables

| Variable | Type and shape | Description |
| --- | --- | --- |
| `SelectData` | `double [trial, ROI, frame]` | Passive-listening calcium signal in `DeltaF/F0 x 100`. |
| `nnspike` | `double`, same shape as `SelectData` | Nonnegative deconvolved activity estimate derived from `SelectData`. |
| `SelectSArray` | `double [trial, 1]` | Tone frequency for each passive trial, in Hz. |
| `frame_rate` | scalar `double` | Imaging rate in Hz. Passive tone onset occurred 1 s after trial start, so the onset-frame number is numerically equal to `frame_rate`. |


## 2. Compact labeled session data

`02_compact_label_data` contains one compact active-task file per session:

```text
SessN_extract_data.mat
```

Each file contains seven variables:

| Variable | Type and shape | Description |
| --- | --- | --- |
| `Neuron_data` | `double [trial, ROI, frame]` | Tone-aligned calcium signal copied from `data_aligned` in the corresponding full task session. Values remain in `DeltaF/F0 x 100`; `NaN` padding may be present. |
| `Labels` | `single [trial, 3]` | Three trial labels: stimulus category, animal choice, and trial outcome. |
| `Stim_toneFreq` | `int32 [1, trial]` | Tone frequency in Hz. |
| `Frame_rate` | scalar `double` | Imaging rate in Hz. |
| `Start_frame` | scalar `double` | One-based MATLAB frame number corresponding to tone onset in `Neuron_data`. |
| `lick_time_aligned` | `int32 [1, trial]` | Response time in ms on a clock where tone onset is 1,000 ms; `0` indicates no response. |
| `reward_time_aligned` | `int32 [1, trial]` | Reward time on the same clock; `0` indicates no reward. |

The columns of `Labels` are:

| Column | Meaning | Codes |
| ---: | --- | --- |
| 1 | Frequency category | `0` = low; `1` = high |
| 2 | Choice | `0` = left; `1` = right; `2` = no response |
| 3 | Outcome | `0` = responded but unrewarded; `1` = rewarded; `2` = no response |


The aligned times were calculated from the full-session controller fields as follows:

```text
lick_time_aligned   = Time_answer - Time_stimOnset + 1000
reward_time_aligned = Time_reward - Time_stimOnset + 1000
```

## 3. Model-ready tensor

`03_model_ready_tensors/t_200_merged.mat` contains two variables:

| Variable | Type and shape | Description |
| --- | --- | --- |
| `Neuron_data` | `single [9898, 200, 137]` | Merged neural-activity tensor in `[trial, neuron, frame]` order: 9,898 trials, 200 neuron positions, and 137 frames. |
| `Labels` | `int64 [1, 9898]` | Binary frequency-category label aligned one-to-one with the first tensor dimension: `0` = low; `1` = high. |

The label distribution is:

| Label | Meaning | Trials | Percentage |
| ---: | --- | ---: | ---: |
| `0` | Low-frequency category | 4,974 | 50.253% |
| `1` | High-frequency category | 4,924 | 49.747% |




