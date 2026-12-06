# ShopSense AI
### Online Shopping Purchase Prediction using Supervised Machine Learning

ShopSense AI is a supervised machine learning project that predicts whether an online shopping session is likely to result in a purchase (`Revenue = True`) or not (`Revenue = False`). It uses visitor browsing behavior, session engagement, page interaction, and visitor-related features to classify purchase outcomes.

## Project Overview

The project treats purchase prediction as a **binary classification** problem. A Decision Tree Classifier is trained using session-level data from the Online Shoppers Purchasing Intention dataset.

The target column is `Revenue`:
- `True`: the shopping session resulted in a purchase.
- `False`: the shopping session did not result in a purchase.

## Dataset Features

The dataset contains 18 columns: 17 input features and the `Revenue` target.

Feature groups include:
- **Page activity:** `Administrative`, `Informational`, `ProductRelated`
- **Time spent:** `Administrative_Duration`, `Informational_Duration`, `ProductRelated_Duration`
- **Engagement metrics:** `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
- **Visitor and session context:** `Month`, `VisitorType`, `Weekend`
- **Technical and traffic information:** `OperatingSystems`, `Browser`, `Region`, `TrafficType`

## Machine Learning Workflow

1. Load the dataset using Pandas.
2. Separate the input features (`X`) and target (`y = Revenue`).
3. Identify numerical and categorical features.
4. Split the data into training and testing sets using an 80:20 split, with stratification.
5. Preprocess numerical features using `StandardScaler`.
6. Encode categorical features using `OneHotEncoder(handle_unknown="ignore")`.
7. Combine preprocessing and the classifier in a Scikit-learn `Pipeline`.
8. Train a `DecisionTreeClassifier`.
9. Evaluate predictions using classification metrics and a confusion matrix.
10. Tune model hyperparameters using `GridSearchCV` with 5-fold cross-validation and F1 scoring.

## Model Details

The initial Decision Tree Classifier uses:
- `max_depth=6`
- `min_samples_leaf=30`
- `class_weight="balanced"`
- `random_state=42`

The hyperparameter search tests:
- `max_depth`: `[4, 6, 8]`
- `min_samples_leaf`: `[20, 30, 50]`

## Results

The notebook reports these results for the initial model:

| Metric | Result |
|---|---:|
| Test accuracy | 94% |
| Test F1 score | 0.7143 |
| Best cross-validation F1 from GridSearchCV | 0.7785 |

**Best GridSearchCV parameters:**
- `model__max_depth`: `4`
- `model__min_samples_leaf`: `20`

The initial model's test classification report shows:
- No-purchase class (0): precision 1.00, recall 0.94, F1-score 0.97
- Purchase class (1): precision 0.56, recall 1.00, F1-score 0.71

The test set contains 185 no-purchase sessions and 15 purchase sessions. Since the classes are imbalanced, accuracy alone does not tell the full story; F1 score, precision, and recall are also important.

**Important:** The test metrics above are from the initially configured model. GridSearchCV reports a best cross-validation F1 score, but the notebook does not show a separate test evaluation of `grid.best_estimator_`. Therefore, 0.7785 is a cross-validation score, not the tuned model's test score.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Repository Structure

The recommended GitHub repository name is **`shopsense-ai`**.

```text
shopsense-ai/
├── shop_smart.ipynb
├── online_shoppers.csv
└── README.md
```

Keep `shop_smart.ipynb` and `online_shoppers.csv` in the same folder if the notebook loads the CSV using a relative filename.

## How to Run

1. Clone or download the repository.
2. Install the required libraries:

   ```bash
   pip install pandas numpy scikit-learn matplotlib jupyter
   ```

3. Make sure `shop_smart.ipynb` and `online_shoppers.csv` are in the same directory.
4. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `shop_smart.ipynb` and run the cells in order.

## Project Objective

The objective of ShopSense AI is to explore how machine learning can use online visitor-session data to identify shopping sessions that are likely to convert into purchases. This is an educational machine learning project; predictions are not guarantees of customer behavior.

---

**Built as a Supervised Machine Learning project.**
