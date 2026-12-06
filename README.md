# BioVid Speaker Identification: Multimodal Bayesian Deep Learning

Speaker identification from **voice and lip movements**, with uncertainty estimation via Monte Carlo Dropout. Audio and video models are trained separately and combined by late fusion; the multimodal system is evaluated on 43 speakers.

## Team project

Developed by Francesca Calcagno and [Nicolò Occhino](https://github.com/nico-occhino) for the Deep Learning course (M.Sc. Data Science, University of Catania). The full write-up is in [`report_biovid.pdf`](report_biovid.pdf).

## Approach

- **Audio**: Mel-spectrograms (librosa) fed to a CNN.
- **Video**: 16 lip-region frames of 128×64 per clip, fed to a CNN.
- **Models**: a lightweight CNN with global average pooling (~153K parameters) and a replication of the CNNMC architecture from the reference paper (~25M parameters).
- **Fusion**: late fusion of the audio and video branches (~307K parameters).
- **Uncertainty**: Monte Carlo Dropout (T = 30 stochastic passes, p = 0.4).
- **Evaluation**: 5-fold stratified cross-validation, reported as accuracy and Equal Error Rate (EER).
- **Dashboard**: Streamlit app to explore results.
- Training was run on a Kaggle T4 GPU.

## Dataset

The data comes from the BioVid dataset introduced in:

> Spata et al., *EURASIP Journal on Information Security*, 2025. https://doi.org/10.1186/s13635-025-00221-7

It contains "in the wild" recordings made with different smartphone microphones, with videos already cropped on the lips. The data is **not included** in this repository. Place it under `data/`, one folder per speaker, for example:

```
data/<speaker>/VID_20240425_123033_FLAG.mp4
```

Splits are made at video level: the same video never appears in both training and validation.

## Results

5-fold stratified cross-validation, mean ± std.

| Model | Accuracy | EER |
|---|---|---|
| Audio | 0.2846 ± 0.039 | 10.63% |
| Audio (paper replication) | 0.8184 ± 0.024 | 1.54% |
| Video | 0.8753 ± 0.021 | 0.39% |
| **Multimodal (late fusion)** | **0.9400 ± 0.028** | **0.19%** |

Raw metrics are in [`results/`](results/).

## Project structure

```
src/         models, training, datasets, utilities
dashboard/   Streamlit dashboard
results/     metrics.json and summary.txt for each experiment
docs/        project documentation
report_biovid.pdf
requirements.txt
```

## Usage

```bash
pip install -r requirements.txt
```

Training (run from `src/`):

```bash
cd src
python train.py --mode audio
python train.py --mode audio --paper
python train.py --mode video
python train.py --mode multimodal
```

Dashboard:

```bash
cd dashboard
streamlit run overview_dashboard.py
```

## Limitations

- Small dataset (43 speakers), so results may not generalise to other recording conditions.
- The data is not redistributed here; it must be obtained separately.
