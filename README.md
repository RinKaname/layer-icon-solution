# Layered Icon Stack Reconstruction Solution

Multimodal Vision-Language Grounding and Occlusion Depth Ranking Pipeline for the Layered Icon Stack Reconstruction Challenge.

---

## 📌 Problem Overview
Given a single 2D composite image composed of up to 6 overlapping icons (rendered with occlusion, varying opacities, and distinct depth planes) and a candidate pool of 24 metadata cards, the goal is to:
1. **Identify** the exact subset of icons present in the composite scene.
2. **Order** the identified icons from **bottom (background)** to **top (foreground)**.

---

## 🏗️ Architecture & Approach
* **Vision-Language Backbone**: Uses Google's `SigLIP` (`google/siglip-base-patch16-256`) or OpenAI's `CLIP` to project candidate metadata prompts and visual features into a shared embedding space.
* **Dual-Head Multi-Task Structure**:
  * **Presence Head**: Binary classifier per candidate to select the top 6 most likely icons.
  * **Pairwise Depth Regressor**: Continuous depth scoring $z_i$ that penalizes inverted layer orderings via pairwise margin ranking loss ($L = \max(0, m - (z_{front} - z_{back}))$).
* **Metric-Optimized Evaluation**: Exact local implementation of competition metrics (`PresentF1`, `OrderedPairF1`, `AdjacentLinkF1`, `ExtremeAccuracy`, `ExactStack`, and family-weighted bottom-20% evaluation).

---

## 📁 Repository Structure
```
├── kaggle_starter.ipynb     # Self-contained Kaggle notebook ready for T4/P100 GPU
├── train_pipeline.py        # Modular PyTorch training & inference script
├── metric.py                # Official competition evaluation suite
├── public/
│   ├── competition.md       # Full challenge specification & rules
│   ├── train.csv            # Training metadata and stack labels
│   ├── test.csv             # Test metadata
│   ├── sample_submission.csv
│   └── images/              # Scene images (train/test)
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Kaggle Notebook (Recommended)
1. Upload `kaggle_starter.ipynb` to Kaggle.
2. Attach the dataset (`/kaggle/input/datasets/chakrabhuanavdeva/layered-icon-stack-reconstruction`).
3. Turn **GPU ON** and **Internet ON**.
4. Run all cells to train and produce `submission.csv`.

### 2. Standalone Python Script
```bash
# Run complete training and validation pipeline
python train_pipeline.py
```
