# Grid Traffic Demand Prediction

A robust, regime-specialized machine learning pipeline built to predict traffic demand (0-1) across different road types. This solution was developed for the Gridathon competition and focuses heavily on generalization under an extremely constrained data regime (2 days of data: Day 48 and Day 49).

---

## 🏆 Performance & Generalization Journey

This repository highlights a classic machine learning lesson: **local validation score inflation vs. true test generalization**. 

| Phase / Pipeline | Validation Split | Post-Hoc Calibration | Local $R^2$ | Platform Test Score | Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Initial Base XGBoost** | Day 48 → Day 49 | None | 0.8453 | - | Baseline |
| **Isotonic Calibrated Ensemble** | Day 49 Only | Full Isotonic (31 bins) | 0.8751 | 87.0755 | Overfit |
| **Optuna Tuned + Isotonic** | Day 49 Only | Full Isotonic (31 bins) | **0.9008** | - | Overfit |
| **Pipeline V3 (Robust)** | Day 48 late + Day 49 | **None** | 0.7833 | **89.3334** | **Selected Final** |

### Key Architectural Breakthroughs
1. **Regime Specialization**: Decoupling the data into three separate models (Highway, Residential, and Street) dramatically improved model focus. Highway traffic distribution is highly skewed and benefited from specialized log-transformations.
2. **Preventing Leakage**: Corrected early target encoding and lag feature strategies to strictly compute out-of-fold statistics, eliminating data leakage from training into validation.
3. **The Calibration Trap**: While Isotonic Regression on validation predictions boosted local validation scores from ~0.84 to ~0.90, it severely overfit the validation day's distribution. Removing post-hoc calibration and enforcing strong model regularization (high L2 leaf regularization, shallow trees, row/column subsampling) yielded the best test performance (89.33).
4. **Seed Ensembling**: Instead of relying on a single seed's variance, predictions from a 5-seed ensemble are averaged to provide maximum stability.

---

## 📂 Repository Structure

```
.
├── .gitignore               # Excludes large CSV datasets, virtual env, and caches
├── README.md                # Project documentation and journey
├── requirements.txt         # Pinned python dependencies
├── train.py                 # The clean, production-ready pipeline script
├── solution.ipynb           # Walkthrough Jupyter notebook with visualizations & exploration
└── research/                # Folder containing the 30+ iterative experiments for reference
```

---

## 🛠️ Getting Started & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/grid-traffic-demand.git
cd grid-traffic-demand
```

### 2. Set Up Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Activate virtual environment (macOS/Linux)
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the Datasets
Create a directory named `dataset/` in the root folder and place the competition files there:
- `dataset/train.csv`
- `dataset/test.csv`

---

## 🚀 Running the Pipeline

To train the models, run Optuna hyperparameter searches per regime, evaluate the validation set, and generate the final test predictions:

```bash
python train.py
```

This will:
1. Decode geohashes into latitude/longitude.
2. Extract time, cyclical time ($sin$/$cos$), and peak hour features.
3. Apply leak-free out-of-fold target encoding.
4. Split the data into Highway, Residential, and Street regimes.
5. Run Optuna search space optimization using strong regularization bounds.
6. Evaluate the validation set with a robust 5-seed average ensemble.
7. Predict on the test set and output `submission_final.csv`.

---

## 🧠 Final Hyperparameters (V3 Regularization)

To ensure the models did not memorize spatial/temporal noise from the 2-day training data, we forced Optuna to select parameters from a highly constrained search space:

* **Max Tree Depth**: $2$ to $5$ (shallower trees to prevent high-dimensional interactions).
* **L2 Leaf Regularization**: $5$ to $30$ (extremely strong penalty to flatten leaf values).
* **Subsampling**: $0.5$ to $0.9$ (forces variety across trees).
* **Min Data In Leaf**: $10$ to $50$ (prevents tree splits on tiny geohash pockets).
