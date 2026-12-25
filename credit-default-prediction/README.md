# Credit Card Default Prediction

An end-to-end machine learning project exploring how to predict next-month credit card default from incomplete, imbalanced customer data. Developed as an individual university coursework project using Python and scikit-learn.

**Highlights:** 24,000 development records · 23 predictors · 40% missingness per predictor · 8-fold stratified cross-validation · **0.513 positive-class F1** on the development folds.

## The problem

Only 22.1% of development records are defaults, so accuracy alone can obscure poor detection of the positive class. The goal was to compare classifiers and improve the balance between precision and recall, while keeping preprocessing inside each cross-validation fold.

![Missing values by feature](images/missing_values.png)

## Approach

1. Explored missingness, class balance, credit limit and repayment status.
2. Built pipelines with median imputation for numerical features and categorical imputation plus one-hot encoding. Preprocessing was fitted separately within each training fold.
3. Compared decision tree, random forest, Gaussian naïve Bayes and k-nearest neighbours using stratified 8-fold cross-validation. The latter two pipelines included numerical scaling.
4. Investigated random-forest hyperparameters, then searched probability thresholds on held-out fold predictions to improve positive-class F1. The final model used a separate category for missing categorical values.
5. Refit the final pipeline on all development data and generated predictions for 6,000 test records.

![Initial model comparison](images/model_comparison.png)

## Results

The final random forest uses 300 trees, entropy, maximum depth 20, minimum leaf size 3 and a selected threshold of 0.25. Metrics are mean ± standard deviation across the eight development folds.

| Metric | Result |
| --- | ---: |
| Positive-class F1 | 0.5130 ± 0.0133 |
| Positive-class precision | 0.4771 ± 0.0127 |
| Positive-class recall | 0.5549 ± 0.0173 |
| Macro F1 | 0.6799 ± 0.0086 |
| Balanced accuracy | 0.6911 ± 0.0094 |
| Accuracy | 0.7670 ± 0.0067 |

![Precision, recall and F1 by threshold](images/threshold_optimization.png)

**Interpretation:** These are development cross-validation results, not an independent test score. Model and threshold selection used the same development folds, so performance may be optimistic; the hidden test F1 is unknown. A nested cross-validation or untouched holdout evaluation would provide a more reliable estimate. This is an educational experiment, not a lending decision system.

## Reproduce

The course-provided datasets are not included. Obtain the permitted `development.csv` and `test.csv` files separately and place them in the project root. The development file requires `client_id`, `defaulted_next_month` (labels `yes`/`no`) and 23 predictor columns; the test file requires the same predictor columns. The submission script expects 6,000 test rows.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The script selects a threshold using out-of-fold predictions, prints fold metrics, and writes `predictions.csv`. The output follows the original coursework submission format: 6,000 prediction rows followed by one row of five rounded validation metrics; it is not a conventional rectangular CSV. The random seed is 42. Full execution trains eight forests plus a final forest and can take substantial time.

The original environment was Python 3.12.10, NumPy 2.5.4, pandas 3.0.6 and scikit-learn 1.9.1; the dependency file records these versions.

## Tools and scope

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

AI assistance was used to help understand requirements, explain methods, and draft or debug code and documentation. The project author ran and checked the submitted work and remains responsible for its interpretation.
