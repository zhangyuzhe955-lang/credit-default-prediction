from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# 1. Load data
train = pd.read_csv("development.csv")
test = pd.read_csv("test.csv")

X = train.drop(columns=["client_id", "defaulted_next_month"])
y = train["defaulted_next_month"]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()


# 2. Use the same preprocessing and random forest as the notebook
rf_numeric = SimpleImputer(strategy="median")

rf_categorical = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="missing"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

rf_preprocessor = ColumnTransformer([
    ("numeric", rf_numeric, numeric_features),
    ("categorical", rf_categorical, categorical_features)
])

rf_candidate = Pipeline([
    ("preprocessor", rf_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        criterion="entropy",
        max_depth=20,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    ))
])


# 3. Eight-fold validation: collect held-out probabilities
cv = StratifiedKFold(
    n_splits=8,
    shuffle=True,
    random_state=42
)

oof_probabilities = np.zeros(len(X))
fold_number = np.zeros(len(X), dtype=int)

for fold, (train_index, validation_index) in enumerate(cv.split(X, y)):
    fold_model = clone(rf_candidate)

    fold_model.fit(
        X.iloc[train_index],
        y.iloc[train_index]
    )

    yes_position = list(fold_model.classes_).index("yes")

    oof_probabilities[validation_index] = (
        fold_model.predict_proba(X.iloc[validation_index])[:, yes_position]
    )

    fold_number[validation_index] = fold


# 4. Select the threshold using validation F1
threshold_rows = []

for threshold in np.arange(0.20, 0.501, 0.01):
    fold_scores = []

    for fold in range(cv.n_splits):
        rows = fold_number == fold
        y_true = y.iloc[np.where(rows)[0]]

        y_predicted = np.where(
            oof_probabilities[rows] >= threshold,
            "yes",
            "no"
        )

        fold_scores.append({
            "accuracy": accuracy_score(y_true, y_predicted),
            "precision": precision_score(
                y_true, y_predicted,
                pos_label="yes", zero_division=0
            ),
            "recall": recall_score(
                y_true, y_predicted,
                pos_label="yes", zero_division=0
            ),
            "f1": f1_score(
                y_true, y_predicted,
                pos_label="yes", zero_division=0
            ),
            "macro_f1": f1_score(
                y_true, y_predicted,
                average="macro", zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_true, y_predicted
            )
        })

    fold_scores = pd.DataFrame(fold_scores)
    result = {"threshold": threshold}

    for metric in fold_scores.columns:
        result[metric + "_mean"] = fold_scores[metric].mean()
        result[metric + "_std"] = fold_scores[metric].std()

    threshold_rows.append(result)

threshold_results = pd.DataFrame(threshold_rows)

best_row = threshold_results.loc[
    threshold_results["f1_mean"].idxmax()
]

best_threshold = float(best_row["threshold"])


# 5. Train on all development data and predict the test set
final_model = clone(rf_candidate)
final_model.fit(X, y)

X_test = test[X.columns]
yes_position = list(final_model.classes_).index("yes")
yes_probabilities = final_model.predict_proba(X_test)[:, yes_position]

test_predictions = np.where(
    yes_probabilities >= best_threshold,
    "yes",
    "no"
)


# 6. Write the required submission format
metric_order = ["accuracy", "precision", "recall", "f1", "macro_f1"]

prediction_lines = [f"{label}," for label in test_predictions]

metrics_line = ",".join(
    f"{best_row[metric + '_mean']:.3f}"
    for metric in metric_order
) + ","

all_lines = prediction_lines + [metrics_line]

assert len(test_predictions) == 6000
assert len(all_lines) == 6001

output_path = Path("predictions.csv")
new_content = "\n".join(all_lines) + "\n"

# Compare with the file already generated in the notebook
if output_path.exists():
    old_content = output_path.read_text(encoding="utf-8")
    print("Matches notebook prediction file:", old_content == new_content)

output_path.write_text(new_content, encoding="utf-8")

print("Selected threshold:", round(best_threshold, 2))
print("Created:", output_path)
print("Number of rows:", len(all_lines))
print("Final metrics row:", metrics_line)

summary = pd.DataFrame({
    "Metric": metric_order,
    "Mean": [best_row[m + "_mean"] for m in metric_order],
    "Std": [best_row[m + "_std"] for m in metric_order]
})

print("\nEight-fold validation results:")
print(summary.round(4).to_string(index=False))
