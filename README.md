# Multimodal Human Activity Recognition on UTD-MHAD

Recognizing 27 human actions from RGB video, depth, skeleton and inertial data, and comparing how different fusion strategies combine them.

**Best result:** skeleton + inertial feature concatenation, **94.4% accuracy / 94.4% macro F1** on unseen subjects.

*Practical work for the Complex Systems and Artificial Intelligence module (Master 2 SDIA), University of Abdelhamid Mehri, Constantine 2, 2026–2027.*

## Dataset

[UTD-MHAD](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html): 27 actions, 8 subjects, up to 4 trials each, 861 clips (3 of the expected 864 are missing: `a8_s1_t4`, `a23_s6_t4`, `a27_s8_t4`).

| Modality | Raw format | Model input |
|---|---|---|
| RGB | 640×480 video, 15 fps | 32 frames × 112×112×3 |
| Depth | 320×240 × T | 32 frames × 112×112 |
| Skeleton | 20 joints × 3 × T | 50 frames × 20 joints × 9 features |
| Inertial | T × 6 (accelerometer, gyroscope) | 8 channels × 128 samples |

The dataset is not included in this repository. A Kaggle copy is available as `anashikforu/utd-mhad`.

## Data Samples

### Action 1: swipe left (subject 1, trial 1)

RGB, depth, inertial and skeleton data for the same clip.

![Action 1, all modalities](assets/samples/a1_s1_t1.png)

### Action 27: squat (subject 8, trial 3)

![Action 27, all modalities](assets/samples/a27_s8_t3.png)

### Depth and skeleton over time

![Depth and skeleton comparison](assets/samples/depth_skeleton_comparison.png)

### Depth video frames (action 10)

![Depth video frames](assets/samples/depth_video_a10.png)

## Evaluation Protocol

- **Subject-independent 50-50 split:** subjects 1, 3, 5, 7 for training (431 clips), subjects 2, 4, 6, 8 for testing (430 clips).
- Normalization statistics are computed on the training set only.
- No validation split: a fixed number of epochs, with no model selection on the test set.

## Results

### Unimodal Baselines

| Modality | Accuracy | Macro F1 | Parameters |
|---|---|---|---|
| Inertial | 82.3% | 81.2% | 0.40 M |
| Skeleton | 81.6% | 80.8% | 0.40 M |
| Depth | 25.3% | 17.7% | 1.50 M |
| RGB | 14.9% | 9.4% | 1.50 M |

![Unimodal comparison](assets/unimodal/accuracy_macro_f1.png)

RGB and depth perform poorly with these models, so fusion experiments use skeleton and inertial. This reflects this setup (small networks, 431 training clips), not the limit of those modalities.

<details>
<summary>Unimodal confusion matrices</summary>

| Skeleton | Inertial |
|---|---|
| ![Skeleton](assets/unimodal/skeleton.png) | ![Inertial](assets/unimodal/inertial.png) |

| Depth | RGB |
|---|---|
| ![Depth](assets/unimodal/depth.png) | ![RGB](assets/unimodal/rgb.png) |

</details>

### Fusion Strategies (Skeleton + Inertial, 30 epochs)

| Strategy | Idea | Accuracy | Macro F1 | Parameters |
|---|---|---|---|---|
| **Feature concatenation** | Join the two feature vectors, then classify | **94.4%** | **94.4%** | 0.43 M |
| Mid token fusion | Combine the two token sequences inside the network | 92.6% | 92.4% | 0.76 M |
| Decision fusion | Combine the outputs of per-modality classifiers | 80.9% | 80.3% | 0.31 M |

![Fusion comparison](assets/fusion/metrics.png)

![Training loss](assets/fusion/training_loss.png)

![Confusion matrices](assets/fusion/confusion_matrices.png)

### Additional Experiments

| Experiment | Accuracy | Note |
|---|---|---|
| Averaging the probabilities of the two unimodal models | 90.9% | No joint training |
| MSTT mid-level fusion (1.22 M parameters, 40 epochs) | 80.0% | Train accuracy 98.8%, which indicates overfitting |

## Analysis

- **Fusion helps:** feature concatenation gains about 12 points over the best single modality.
- **Simpler worked better here:** concatenation beat the larger token-fusion and MSTT models.
- **Decision fusion underperformed:** it scored below both unimodal baselines and well below simple probability averaging. Its training loss stayed near 0.5, so it was probably under-trained.
- **Hardest cases for the best model:** tennis serve (recall 62.5%), often confused with baseball swing, and right-hand catch (F1 68.8%).

## Comparison with Literature (50-50 split, skeleton + inertial)

| Method | Accuracy |
|---|---|
| Feature concatenation (this work, one run) | 94.4% |
| DMFT teacher (Li et al., 2023) | 93.97% |
| MATN (reported by Li et al.) | 92.72% |

The gap to DMFT is about 2 test clips, so the results should be read as comparable.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/        # UTD-MHAD.ipynb
├── assets/
│   ├── samples/      # data visualizations
│   ├── unimodal/     # baseline plots
│   └── fusion/       # fusion plots
├── results/          # metrics as CSV
└── docs/             # references
```

## How to Run

1. Open `notebooks/UTD-MHAD.ipynb` on Kaggle (a Tesla T4 GPU was used).
2. Add the `anashikforu/utd-mhad` dataset as input.
3. Run the cells in order: exploration, preprocessing, unimodal baselines, fusion.

For a local run, install the dependencies with `pip install -r requirements.txt` and change the input paths in the notebook.

## Limitations and Next Steps

- Single random seed and a single split. Next: several seeds and leave-one-subject-out (LOSO) evaluation.
- Add a validation subject for epoch and hyperparameter selection.
- Improve RGB and depth with pretrained encoders, then try gated or attention-based fusion.

## References

See [docs/references.md](docs/references.md).

## Author

Abdelileh
