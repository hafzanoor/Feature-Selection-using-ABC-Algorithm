# Feature Selection using the Boolean Artificial Bee Colony (BABC) Algorithm

This project implements the **Boolean Artificial Bee Colony (BABC)** algorithm from scratch in Python
to select a small subset of features for tumour classification on the Breast Cancer (Wisconsin)
dataset from scikit-learn (569 samples, 30 features, malignant vs. benign).

The aim is a simpler, faster model that keeps the predictive accuracy of the full model.

## Method

1. **Data:** 80/20 stratified train–test split. Features are standardized with a scaler fitted on
   the training set only. The test set is used only once, at the end.
2. **Baseline:** Random Forest (100 trees) trained on all 30 features.
3. **Fitness function:** each candidate is a binary feature mask, scored by

   F = α · Acc_CV + (1 − α) · (1 − |S| / D),  with α = 0.9,

   where Acc_CV is the 3-fold cross-validated accuracy on the **training set**, |S| the number of
   selected features and D = 30.
4. **BABC search** (10 food sources, 30 iterations, abandonment limit 10):
   - **Employed bees** search around their own food source with a randomly chosen partner and keep
     the better mask (greedy selection).
   - **Onlooker bees** choose food sources with probability proportional to fitness (roulette wheel).
   - **Scout bees** replace food sources that have not improved for `limit` trials with random masks.
   - **Binary neighbour operator:** each bit flips with probability |tanh(φ·(x_ij − x_kj))|,
     φ ~ U(−1, 1) (V-shaped transfer function), plus one random bit flip to keep exploring.
5. **Evaluation:** a Random Forest is retrained on the selected features and tested on the held-out
   test set.

## Results (held-out test set, 114 samples)

| | All features | BABC-selected features |
|---|---|---|
| Number of features | 30 | **5** |
| Test accuracy | 95.61% | **95.61%** |
| Test macro F1 | 0.9526 | **0.9526** |

**BABC reduced the number of features by 83.3% (30 → 5) with no loss in test accuracy.**

Selected features (seed 42): mean concavity, fractal dimension error, worst texture, worst area,
worst smoothness.

**Stability.** BABC is stochastic, so the search was repeated with other random seeds on the same
data split:

| Search seed | Features selected | Test accuracy |
|---|---|---|
| 42 (notebook) | 5 | 95.61% |
| 1 | 5 | 97.37% |
| 2 | 6 | 95.61% |

Every run kept only 5–6 of the 30 features and matched or exceeded the accuracy of the full model.
*worst texture*, *worst area* and *worst smoothness* were selected in every run.

The search evaluates about 600 distinct feature subsets and takes about 3 minutes on a laptop CPU.

## How to run

```bash
pip install numpy pandas scikit-learn matplotlib
jupyter notebook Feature_Selection_using_BABC.ipynb
```

## Tools

Python, NumPy, pandas, scikit-learn, Matplotlib.
