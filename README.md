# Chord Recognition from Audio with Pretrained Music Embeddings

Frame-level automatic chord recognition on the **RWC Popular Music** collection
(100 songs). Each song is cut into 0.1-second frames, and every frame is labelled
with one of **25 chord classes**: 12 roots × {major, minor}, plus `N` (no chord).

Audio is encoded by the frozen, self-supervised music model
[MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M). A chord classifier
(**bidirectional GRU + Transformer**) is trained on top of those embeddings.
Two further studies look past plain accuracy: whether the model labels
**repeated sections** (e.g. every chorus) consistently, and whether
**conformal prediction sets** keep their promised coverage on music.

## Results

All numbers are **out-of-fold**. Songs are split into 5 folds, and every song is
predicted by a model that never saw it during training.

| Model | Frame accuracy |
|---|---:|
| Linear probe (logistic regression on single frames) | 52.7% |
| Temporal Transformer (3 layers, whole-song context) | 56.7% |
| **BiGRU + Transformer (`StrongChordNet`)** | **70.7%** |

- **Errors are mostly musically close.** The most frequent confusions are a
  major/minor swap on the same root (e.g. E minor ↔ E major) and roots a fifth
  apart (C ↔ G).
- **Repeated-section consistency.** The model disagrees with itself across
  repeats of a section more than the ground-truth chords do (+0.056, 95% CI
  [+0.040, +0.072]). That measurement is robust across alignment settings,
  seeds and statistical tests (76/100 songs, Wilcoxon p ≈ 5×10⁻¹⁰). But a
  ceiling-controlled comparison shows it is **not repeat-specific**. At equal
  true-chord similarity, the model is *more* consistent on repeated sections
  than on non-repeated ones. The effect is a general inconsistency between
  distant parts of a song, and repeats are the best-handled case. Full write-up:
  [`verification/VERDICT.md`](verification/VERDICT.md).
- **Conformal prediction sets** (textbook APS, target 90%) give 89.9% marginal
  coverage (mean set size 4.0 of 25 classes). Per-song coverage ranges from
  62.5% to 99.5%, and 9 of 50 test songs fall below 85%, because frames within
  a song are strongly correlated. Details:
  [`results_conformal/summary.txt`](results_conformal/summary.txt).

## How it works

```
audio (44.1 kHz WAV)
  └─ mono, resample to 24 kHz
      └─ MERT-v1-95M (frozen), mean of all 13 hidden layers → 768-d @ 75 Hz
          └─ mean-pool to a 10 Hz frame grid → cached per song (float16)
              └─ chord classifier → 25-class label per frame
                  └─ evaluation: accuracy, consistency across repeats, conformal coverage
```

**Labels.** Chord annotations use Harte syntax (`Ab:min7`, `Eb:maj/3`,
`G:sus4`, …). All 445 distinct labels in RWC-P are reduced to root +
major/minor, or `N`. Inversions and added tones are dropped, and the quality is
decided by the third. Each frame takes the chord active at its centre time.

**StrongChordNet.** LayerNorm → linear projection to 384-d → 2-layer
bidirectional GRU (residual) → 2-layer pre-norm Transformer encoder (6 heads) →
linear output over 25 classes. It is trained for 45 epochs with AdamW (lr 6e-4,
weight decay 0.01), 4 warm-up epochs then cosine decay, dropout 0.3 and label
smoothing 0.1.

## Repository layout

```
config.py              paths, frame rate, chord vocabulary, model and analysis settings
src/data/              metadata, chord parsing and 25-class reduction, section labels, frame alignment
src/features/mert.py   frozen MERT feature extraction, cached to features/
src/models/            LinearProbe, TemporalTransformer, StrongChordNet
src/diagnostic/        repeated-section consistency metrics and the summary decision
src/conformal/         Adaptive Prediction Sets (Romano, Sesia & Candès, 2020)
scripts/               01 data check · 02 feature extraction · 03 training + consistency analysis · 04 conformal analysis
results/               accuracy and consistency summary, per-song CSV, figures
results_conformal/     conformal coverage summary, per-song CSV, figure
verification/          robustness checks on the consistency result (alignment, floor, ceiling, seeds)
```

## Setup

**1. Environment** (Python 3.13 was used; a CUDA GPU is strongly recommended):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the wheel for your GPU
pip install -r requirements.txt
```

Set `FORCE_CPU=1` to run without a GPU. Training is then much slower.

**2. Data** (not included; see [Data and licence](#data-and-licence)). Arrange it as:

```
dataset/
  audio/RWC_P001.wav … RWC_P100.wav          RWC-P audio
  chords/RWC_P001.csv … RWC_P100.csv         chord annotations  (t_start;t_end;chord, seconds)
  structure/RM-P001.CHORUS.TXT … RM-P100…    section annotations (AIST, centiseconds)
  metadata.csv                               song metadata
```

## Running

```bash
python scripts/01_check_data.py         # checks the data, writes results/data_report.txt
python scripts/02_extract_features.py   # MERT features, computed once into features/
python scripts/03_run_diagnostic.py     # 5-fold training of all models + consistency analysis → results/
python scripts/04_run_conformal_gate.py # conformal coverage analysis → results_conformal/

# robustness checks on the consistency result (per weight-init seed)
python verification/gen_preds.py 1337
python verification/analyze.py 1337
python verification/check4_ceiling.py 1337
```

Choices fixed in `config.py`: 10 Hz frames, the 25-class vocabulary, 5 folds
with split seed 1337, and repeated sections defined as identical section labels
within a song (e.g. every `chorus A`). Repeats are compared by resampling each
instance to 64 points on a normalised timeline.

## Data and licence

The RWC Music Database was re-released in 2026 as **RWC 2.0** under
**[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**
(non-commercial use, with attribution):

- Audio: Goto, Balke and Müller, Zenodo, [doi:10.5281/zenodo.17177919](https://doi.org/10.5281/zenodo.17177919)
- Chord labels and metadata: [rwc-music/rwc-annotations](https://github.com/rwc-music/rwc-annotations)
- Section labels (AIST Annotation): [rwc-music/rwc-annotations-archive](https://github.com/rwc-music/rwc-annotations-archive)

No audio, annotations or features are stored in this repository.

## References

- Goto, M., Hashiguchi, H., Nishimura, T. and Oka, R. (2002). RWC Music Database: Popular, Classical, and Jazz Music Databases. *ISMIR*.
- Goto, M. (2006). AIST Annotation for the RWC Music Database. *ISMIR*.
- Harte, C., Sandler, M., Abdallah, S. and Gómez, E. (2005). Symbolic Representation of Musical Chords: A Proposed Syntax for Text Annotations. *ISMIR*.
- Li, Y. et al. (2024). MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training. *ICLR*.
- Romano, Y., Sesia, M. and Candès, E. (2020). Classification with Valid and Adaptive Coverage. *NeurIPS*.
