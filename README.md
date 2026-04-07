# XAI for Credit Card Fraud Detection: SHAP vs ANCHOR

**Final Assignment Explainable AI**  
Stan Rijerse – s1125599

---

## Overview

This project compares two post-hoc, model-agnostic XAI methods applied to a credit card fraud detection model:

- **SHAP (TreeSHAP)** — assigns continuous feature attribution scores based on Shapley values from cooperative game theory *(covered in lectures, Week 4)*
- **ANCHOR** — generates discrete if-then rules that are sufficient to explain individual predictions *(not covered in lectures)*

Both methods are evaluated on an **XGBoost** classifier trained on the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (MLG-ULB, 2016).

**Research Question:** *How do SHAP and ANCHOR explanations compare in terms of faithfulness and stability when applied to a credit card fraud detection model?*

---

## Requirements

- Python 3.8+
- Jupyter Notebook or JupyterLab

Install all dependencies with:

```bash
pip install pandas scikit-learn xgboost shap alibi imbalanced-learn matplotlib seaborn
```

---

## Dataset

1. Go to [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud]
2. Download `creditcard.csv`
3. Place it in the **same folder** as the notebook

The dataset contains 284,807 transactions with 28 PCA-transformed features (V1–V28)

---


## Notebook Structure

| Section | Description |

| **1. Setup** | Imports and optional install commands |
| **2. Load & Preprocess Data** | Drop `Time`, standardise `Amount`, train/test split, SMOTE oversampling |
| **3. Train XGBoost Classifier** | Fit model, evaluate AUC-ROC and classification report |
| **4. SHAP Explanations** | Global beeswarm + importance bar chart; local waterfall for a single fraud instance |
| **5. ANCHOR Explanations** | Rule generation for 50 instances; precision and coverage boxplots |
| **6. Faithfulness Evaluation** | Progressive feature masking — AUC drop after removing top-k SHAP features |
| **7. Stability Evaluation** | 10-run variance analysis for both SHAP (deterministic) and ANCHOR (stochastic) |
| **8. Summary** | Comparison table of both methods across all evaluation criteria |

---
