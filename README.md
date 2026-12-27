# Multimodal Human Activity Recognition Using Deep Fusion Learning

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Multimodal%20Deep%20Learning-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-UTD--MHAD-orange)
![Fusion](https://img.shields.io/badge/Fusion-Feature%20%7C%20Middle%20%7C%20Late-blueviolet)
![Accuracy](https://img.shields.io/badge/Best%20Accuracy-94.4%25-success)

**Learning to Recognize Human Actions from Skeleton and Inertial Data, and Finding the Most Effective Fusion Strategy**

---

## Overview

A single sensor rarely captures everything about a human action. This project studies **how** and **where** to combine modalities inside a deep network for Human Activity Recognition (HAR) on the UTD-MHAD dataset.

Four unimodal models (RGB, depth, skeleton, inertial) are first evaluated. The two strongest, skeleton and inertial, are then combined at three different stages of the network.

**Key finding:** feature-level concatenation is the best strategy, reaching **94.4% accuracy** on unseen subjects, about 12 points above the best single modality.

## Research Questions

1. Which modality is the most informative on its own?
2. Does multimodal fusion improve on the unimodal baselines?
3. At which stage should the modalities be fused?

## Fusion Strategies

| Strategy | Fusion stage | Description |
|---|---|---|
| Feature concatenation | Feature level | Joins the two encoder feature vectors before classification |
| Mid token fusion | Middle level | Combines the two token sequences inside the network |
| Decision fusion | Late level | Combines the outputs of per-modality classifiers |

```mermaid
flowchart LR
    S["Skeleton"] --> ES["Skeleton encoder"]
    I["Inertial"] --> EI["Inertial encoder"]
    ES --> F["Fusion<br/>(feature, middle or late)"]
    EI --> F
    F --> C["27 action classes"]
```

## Dataset

[UTD-MHAD](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html) contains 27 actions performed by 8 subjects, for a total of 861 clips in four modalities.

| Modality | Model input |
|---|---|
| RGB | 32 frames × 112×112×3 |
| Depth | 32 frames × 112×112 |
| Skeleton | 50 frames × 20 joints × 9 features |
| Inertial | 8 channels × 128 samples |

### Data Samples

**Swipe left (subject 1, trial 1)**

![Swipe left](assets/samples/a1_s1_t1.png)

**Squat (subject 8, trial 3)**

![Squat](assets/samples/a27_s8_t3.png)

**Depth and skeleton over time**

![Depth and skeleton](assets/samples/depth_skeleton_comparison.png)

**Depth video frames**

![Depth frames](assets/samples/depth_video_a10.png)

## Experimental Protocol

- **Subject-independent split:** subjects 1, 3, 5, 7 for training (431 clips) and subjects 2, 4, 6, 8 for testing (430 clips).
- **Normalization:** statistics computed on training data only.
- **Training:** 30 epochs, fixed in advance, with no model selection on the test set.

## Results

### 1. Unimodal Baselines

| Modality | Accuracy | Macro F1 |
|---|---|---|
| Inertial | 82.3% | 81.2% |
| Skeleton | 81.6% | 80.8% |
| Depth | 25.3% | 17.7% |
| RGB | 14.9% | 9.4% |

![Unimodal comparison](assets/unimodal/accuracy_macro_f1.png)

### 2. Fusion Comparison (Skeleton + Inertial)

| Rank | Strategy | Accuracy | Macro F1 | Parameters |
|---|---|---|---|---|
| 1 | **Feature concatenation** | **94.4%** | **94.4%** | 0.43 M |
| 2 | Mid token fusion | 92.6% | 92.4% | 0.76 M |
| 3 | Decision fusion | 80.9% | 80.3% | 0.31 M |

![Fusion comparison](assets/fusion/metrics.png)

![Training loss](assets/fusion/training_loss.png)

![Confusion matrices](assets/fusion/confusion_matrices.png)

### 3. Additional Experiments

| Experiment | Accuracy |
|---|---|
| Probability averaging of the two unimodal models | 90.9% |
| MSTT mid-level fusion (40 epochs) | 80.0% |

## Discussion

- **Modalities are complementary.** Skeleton describes body posture, while the inertial sensor measures the motion of the wrist or thigh.
- **Feature-level fusion performed best.** It is accurate, converges fastest and is lighter than mid token fusion.
- **More complexity did not help.** The MSTT model reached 98.8% training accuracy but only 80.0% on the test set, which indicates overfitting.
- **Decision fusion underperformed.** Its high final training loss suggests it was under-trained.
- **Remaining errors.** Tennis serve is often confused with baseball swing, and right-hand catch is also difficult.

## Conclusion

In this setup, concatenating skeleton and inertial features gives the best balance of accuracy and model size. These results come from a single run and should be confirmed with several seeds and leave-one-subject-out evaluation.

## Repository Structure

```
.
├── notebooks/        # UTD-MHAD.ipynb
├── assets/           # figures (samples, unimodal, fusion)
├── results/          # metrics as CSV
├── docs/             # references
├── requirements.txt
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
```

Open `notebooks/UTD-MHAD.ipynb`, set the dataset path, and run the cells in order. The experiments were run on Kaggle with a Tesla T4 GPU.

## Future Work

- Leave-one-subject-out evaluation with multiple random seeds
- Pretrained encoders for RGB and depth
- Gated and attention-based fusion

## References

See [docs/references.md](docs/references.md).

## Author

**Abdelileh**, Master 2 SDIA, University of Abdelhamid Mehri, Constantine 2
