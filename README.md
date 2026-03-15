# Chapter 13 – End-to-End Machine Learning Project (Titanic)

This repository contains a complete end-to-end machine learning pipeline built with Scikit-Learn as part of Chapter 13 from the book **[Grokking Machine Learning](https://www.manning.com/books/grokking-machine-learning)** by **Luis Serrano** (Manning Publications).

> 📖 Original author's repository: [github.com/luisguiserrano/manning](https://github.com/luisguiserrano/manning)

---

## 📁 Repository Structure

```
Chapter-13/
│
├── data/
│   └── titanic.csv                 # Titanic dataset (Kaggle)
│
├── src/
│   ├── data_loader.py              # Load and explore raw data
│   ├── preprocessing.py            # Handle missing values and clean data
│   ├── feature_engineering.py      # Binning, one-hot encoding, feature creation
│   ├── train_model.py              # Train multiple classifiers
│   ├── evaluate.py                 # Evaluate on validation and test sets
│   ├── grid_search.py              # Hyperparameter tuning with GridSearchCV
│   └── visualization.py            # Survival rate plots
│
├── main.py                         # Full pipeline entry point
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚢 Project Overview

The goal of this project is to predict **passenger survival** on the Titanic using a variety of classical machine learning models. This chapter brings together all the concepts learned throughout the book — preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning — into a single, complete pipeline.

- **Dataset:** [Titanic – Machine Learning from Disaster](https://www.kaggle.com/c/titanic) (Kaggle)
- **Task:** Binary classification — predict `Survived` (0 or 1)
- **Approach:** Train and compare multiple models, tune the best candidate with grid search, and evaluate on a held-out test set

---

## ⚙️ Pipeline Steps

### 1. Data Loading & Exploration (`data_loader.py`)
- Load the raw CSV file
- Print shape, column names, missing value counts, and first rows

### 2. Preprocessing (`preprocessing.py`)
- Fill missing `Age` values with the median
- Fill missing `Embarked` values with the mode
- Drop the `Cabin` column (too many missing values)

### 3. Feature Engineering (`feature_engineering.py`)
- **Age binning:** Group ages into decade ranges using `pd.cut`
- **One-hot encoding:** Encode `Sex`, `Embarked`, and `Pclass`
- **Drop unused columns:** Remove `Name`, `Ticket`, `PassengerId`
- Result: ~27 numeric features ready to feed into models

### 4. Train/Validation/Test Split (`train_model.py`)
- **60%** training / **20%** validation / **20%** testing
- Split is done twice using `train_test_split` with a fixed `random_state` for reproducibility

### 5. Model Training (`train_model.py`)
Six models are trained on the same training set:

| Model | Scikit-Learn Class |
|---|---|
| Logistic Regression | `LogisticRegression` |
| Decision Tree | `DecisionTreeClassifier` |
| Naive Bayes | `GaussianNB` |
| Random Forest | `RandomForestClassifier` |
| Gradient Boosting | `GradientBoostingClassifier` |
| AdaBoost | `AdaBoostClassifier` |

### 6. Validation Evaluation (`evaluate.py`)
Each model is evaluated on the validation set using four metrics:
- **Accuracy** – proportion of correctly classified samples
- **Precision** – of predicted positives, how many were actually positive
- **Recall** – of actual positives, how many were correctly identified
- **F1-Score** – harmonic mean of precision and recall

**Results on validation set (approximate):**

| Model | Accuracy | F1-Score |
|---|---|---|
| Logistic Regression | 0.77 | 0.69 |
| Decision Tree | 0.78 | 0.71 |
| Naive Bayes | 0.72 | 0.63 |
| Random Forest | 0.79 | 0.68 |
| **Gradient Boosting** | **0.81** | **0.74** |
| AdaBoost | 0.76 | 0.69 |

✅ **Gradient Boosting** is selected as the best model based on both accuracy and F1-score.

### 7. Hyperparameter Tuning – Grid Search (`grid_search.py`)
The SVM model (which underperformed at 0.68 accuracy) is improved using `GridSearchCV`:
- **Kernel:** RBF
- **C values:** `[0.01, 0.1, 1, 10, 100]`
- **Gamma values:** `[0.01, 0.1, 1, 10, 100]`
- **Cross-validation folds:** 5

Best parameters found: `C=10, gamma=0.01` → Accuracy improved from **0.68 → 0.73**

### 8. Final Test Set Evaluation (`evaluate.py`)
The winning Gradient Boosting model is evaluated on the untouched test set:

| Metric | Score |
|---|---|
| Accuracy | ~0.83 |
| F1-Score | ~0.80 |

> ⚠️ The test set is only used here — never for model selection or tuning decisions (the Golden Rule from Chapter 4).

---

## 🔄 K-Fold Cross-Validation

`GridSearchCV` internally uses **k-fold cross-validation** (k=5) to evaluate each hyperparameter combination. Instead of a single train/validation split, it:
1. Splits the training data into 5 equal portions
2. Trains the model 5 times, each time using 4 portions for training and 1 for validation
3. Reports the average score across all 5 folds

This makes the evaluation more reliable, especially on smaller datasets.

---

## 📊 Visualizations (`visualization.py`)

Two bar plots are generated before modeling to explore the data:
- **Survival rate by passenger class (Pclass)**
- **Survival rate by gender (Sex)**

---

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

---

## ⚙️ Requirements

```
pandas
scikit-learn
seaborn
matplotlib
```

Install with:

```bash
pip install -r requirements.txt
```

---

## 📚 References

- **Book:** [Grokking Machine Learning](https://www.manning.com/books/grokking-machine-learning) — Luis Serrano, Manning Publications
- **Author's GitHub:** [github.com/luisguiserrano/manning](https://github.com/luisguiserrano/manning)
- **Dataset:** [Titanic – Machine Learning from Disaster](https://www.kaggle.com/c/titanic) — Kaggle

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
