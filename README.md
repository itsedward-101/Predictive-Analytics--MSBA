# 💳 Credit Card Approval Prediction
### A Dual-Model Predictive Analytics Framework — Group 2
 
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-006E51?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)
 
---
 
## 📌 Overview
 
This project develops a **dual-model predictive analytics framework** to estimate credit card application approval outcomes. It pairs a high-accuracy **Random Forest** classifier with an interpretable **LASSO Logistic Regression** model — balancing raw predictive power with the transparency required in financial decision-making.
 
> **Business goal:** Help financial institutions identify likely-approved applicants for pre-screening and marketing acquisition, while maintaining model explainability for compliance and fairness review.
 
---
 
## 🎯 Research Questions
 
1. Which applicant characteristics are most strongly associated with credit card approval outcomes?
2. How accurately can approval be predicted using supervised learning techniques?
3. Are there distinct applicant segments with higher approval probabilities that could inform marketing strategy?
---
 
## 📂 Repository Structure
 
```
Predictive-Analytics--MSBA/
├── Group 2 Credit Card Approval P...   # Slide deck presentation
├── Group_2_Credit_Card_Approval...     # Full modeling notebook (.ipynb)
├── Project Report Predictive Analy...  # Technical analysis appendix (.pdf)
└── README.md
```
 
---
 
## 📊 Dataset
 
| Property | Value |
|---|---|
| Source | Credit Card Approval Dataset — Kaggle |
| Observations | 690 |
| Original Features | 16 |
| Target Variable | `Approved` (1 = Approved, 0 = Denied) |
| Class Balance | ~44.5% Approved / ~55.5% Denied |
| Missing Values | 0 (post-cleaning) |
 
---
 
## 🔧 Feature Engineering
 
**Variables removed:**
 
| Variable | Reason |
|---|---|
| Age | Overlaps with `YearsEmployed`; limited separation |
| Married | High collinearity with `BankCustomer` |
| Gender | Weak signal; fairness sensitivity |
| DriversLicense | Administrative; weak approval relationship |
| ZipCode | ~170 unique values — high overfitting risk |
| Citizen | Small subgroup sizes |
 
**Transformations applied:**
- `Income_log` — log transform reduced skewness from 13.14 → 0.51
- `CreditScore` bins — decision-tree binning into Poor / Low / Moderate / High
- One-hot encoding for `Industry` and `Ethnicity`
**Interaction terms retained:**
- `Debt × Moderate Credit Score` — debt is most decisive near the approval boundary
- `YearsEmployed × Log Income` — income is more credible with stable employment tenure
---
 
## 🤖 Model Comparison
 
> Threshold tuned using **F₂ score** (β = 2) via stratified k-fold cross-validation to minimize missed approvals.
 
| Model | Accuracy | Recall | ROC-AUC | Test F₂ |
|---|---|---|---|---|
| Baseline Logistic Regression | 86.96% | 88.52% | 0.9512 | 0.8738 |
| **LASSO Logistic Regression ✦** | 89.86% | 93.44% | 0.9592 | **0.9164** |
| Ridge Logistic Regression | 88.41% | 88.52% | 0.9542 | 0.8795 |
| Elastic Net | 89.86% | 93.44% | 0.9578 | 0.9164 |
| Gaussian Naive Bayes | 74.64% | 86.89% | 0.8972 | 0.8179 |
| Decision Tree (Tuned) | 77.54% | 100.00% | 0.9481 | 0.9077 |
| **Random Forest (Tuned) ✦** | 87.68% | 100.00% | 0.9516 | **0.9472** |
| XGBoost (Tuned) | 89.13% | 98.36% | 0.9593 | 0.9434 |
| SVM Linear | 87.68% | 91.80% | 0.9553 | 0.8974 |
| SVM RBF | 86.96% | 96.72% | 0.9481 | 0.9248 |
 
✦ = selected for dual-model framework
 
---
 
## 🏆 Dual-Model Framework
 
### 🌲 Random Forest — *Predictive Model*
- Highest test F₂: **0.9472**
- **100% recall** on approved applicants — zero missed approvals
- Captures nonlinear relationships and complex feature interactions
- Best suited for operational deployment and applicant screening
### 📉 LASSO Logistic Regression — *Interpretive Model*
- L1 regularization for automatic, auditable feature selection
- Top retained predictors by absolute coefficient magnitude:
| Feature | Coefficient |
|---|---|
| `PriorDefault` | +1.387 |
| `CreditScore_High` | +0.438 |
| `Debt × Moderate CreditScore` | +0.430 |
| `Income_log` | +0.417 |
| `Industry_Healthcare` | −0.366 |
| `BankCustomer` | +0.258 |
| `Employed` | +0.235 |
| `YearsEmployed` | +0.133 |
 
> **Key finding:** `PriorDefault` dominated the model — consistent with repayment history being the strongest single predictor throughout the analysis.
 
---
 
## ⚖️ Fairness & Bias Analysis
 
| Group | Approval Rate |
|---|---|
| Latino | ~14.0% |
| White | ~42.4% |
| Other | ~50.0% |
| Black | ~63.0% |
 
After controlling for financial variables, the Latino indicator remained negative and statistically significant (OR = 0.25, p = 0.019).
 
> ⚠️ This is a **preliminary diagnostic**, not a causal discrimination study. Further review is required before any production deployment.
 
---
 
## 🚀 Getting Started
 
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
git clone https://github.com/your-username/Predictive-Analytics--MSBA.git
cd Predictive-Analytics--MSBA
jupyter notebook Group_2_Credit_Card_Approval_FINAL.ipynb
```
 
---
 
## ⚠️ Limitations
 
- Moderate sample size (690 obs); small subgroups for some ethnicities and industries
- Simplified public dataset — limited external validity to real bank underwriting pipelines
- Omitted variables: full credit history, debt-to-income ratio, assets, loan purpose
- Perfect recall on small test sets should be interpreted with caution
---
 
## 👥 Authors
Edward
Tyler 
Justin
Jonathan
 
*Dataset sourced from Kaggle. Developed for academic purposes.*
