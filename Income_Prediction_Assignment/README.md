# Income Prediction — Adult Census Dataset

ML classification assignment predicting whether an individual earns more or less than $50K/year using the UCI Adult Census Income Dataset.

---

## Project Structure

```
Income_Prediction_Assignment/
├── dataset/
│   └── adult.csv               ← place dataset here
├── output/
│   ├── metrics.csv             ← auto-generated
│   └── confusion_matrix.png    ← auto-generated
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Setup

**1. Clone / download the project**

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Get `adult.csv` from either source:
- [Kaggle — Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income)
- [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/adult)

Place the file at `dataset/adult.csv`.

**4. Run**
```bash
python main.py
```

---

## Tasks Covered

| Task | Description | Marks |
|------|-------------|-------|
| Task 1 | Dataset Understanding | 10 |
| Task 2 | Data Cleaning | 20 |
| Task 3 | Feature Engineering | 15 |
| Task 4 | Model Building | 30 |
| Task 5 | Performance Evaluation | 15 |

---

## Models Trained

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

---

## Output

- `output/metrics.csv` — Accuracy, Precision, Recall, F1 Score, ROC-AUC for all models
- `output/confusion_matrix.png` — Confusion matrix grid for all 5 models

---

## Notes

- Missing values (`?`) are replaced with column mode.
- Outliers in `capital-gain` and `capital-loss` are removed using IQR.
- All categorical columns are label-encoded.
- Features are standardized using `StandardScaler`.
- 80/20 stratified train-test split with `random_state=42`.