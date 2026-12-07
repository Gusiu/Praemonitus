"""Training: compare models with cross-validation, choose the decision threshold, train the
final model, test it once and save it together with its model card.

Run ``python -m ml.train`` to rebuild models/model.joblib and models/model_card.json from
data/raw/ai4i2020.csv. The result is always the same (fixed random_state everywhere).
"""

import json
import platform
import time
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml.data import (
    CARD_PATH,
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    EXPECTED_SHA256,
    INPUT_FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PRODUCT_TYPES,
    RANDOM_STATE,
    add_physics_features,
    features_and_target,
    load_raw,
    physics_feature_names,
    sha256_file,
    split_train_test,
)
from ml.evaluate import (
    COST_RATIOS,
    CV_SCORING,
    DEFAULT_COST_RATIO,
    cost_scorer,
    cv_summary,
    decision_scorers,
    metrics_at_threshold,
)

# The same 5 folds for every model, so all models are compared on the same data.
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# Number of candidate thresholds checked when the decision threshold is tuned.
N_THRESHOLDS = 200

# Numeric columns of the two feature sets; both also get the one-hot encoded product type.
FEATURE_SETS = {
    "raw": NUMERIC_FEATURES,
    "physics": NUMERIC_FEATURES + DERIVED_FEATURES,
}

# Chosen after the cross-validated comparison on the training set (notebook chapter 6).
SELECTED_MODEL = "rf"
SELECTED_FEATURE_SET = "physics"

# The compared models: name for the tables, the classifier, whether the numeric columns are
# standardised (only logistic regression needs it), the hyperparameters tried in the grid
# search and how easy the model is to interpret. class_weight gives the rare failures
# (about 3% of the runs) more weight.
MODEL_SPECS = {
    "dummy": {
        "label": "Dummy (most frequent)",
        "estimator": DummyClassifier(strategy="most_frequent"),
        "scale": False,
        "grid": {},
        "interpretability": "n/a",
    },
    "logreg": {
        "label": "Logistic regression",
        "estimator": LogisticRegression(class_weight="balanced", max_iter=2000),
        "scale": True,
        "grid": {"clf__C": [0.1, 1.0, 10.0]},
        "interpretability": "high (coefficients)",
    },
    "tree": {
        "label": "Decision tree",
        "estimator": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "scale": False,
        "grid": {"clf__max_depth": [3, 4, 5, 6, 8]},
        "interpretability": "high (rules)",
    },
    "rf": {
        "label": "Random forest",
        "estimator": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "scale": False,
        "grid": {},
        "interpretability": "low (ensemble)",
    },
    "hgb": {
        "label": "Hist gradient boosting",
        "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "scale": False,
        "grid": {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, None]},
        "interpretability": "low (ensemble)",
    },
}


def build_pipeline(model_key, feature_set):
    """Model pipeline: features -> scaling and one-hot encoding -> classifier.

    All preprocessing is inside the pipeline, so in cross-validation it is fitted only on the
    training folds, and the application computes the features with the same code as training.
    """
    spec = MODEL_SPECS[model_key]
    numeric_columns = FEATURE_SETS[feature_set]  # KeyError for an unknown feature set

    # "physics" adds the derived features; "raw" passes the inputs on unchanged.
    if feature_set == "physics":
        features = FunctionTransformer(
            add_physics_features, feature_names_out=physics_feature_names
        )
    else:
        features = "passthrough"

    # Only the listed columns are kept: identifiers and failure flags never reach the model.
    prep = ColumnTransformer(
        [
            ("num", StandardScaler() if spec["scale"] else "passthrough", numeric_columns),
            (
                "cat",
                OneHotEncoder(categories=[list(PRODUCT_TYPES)], handle_unknown="error"),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", features), ("prep", prep), ("clf", clone(spec["estimator"]))])


def compare_models(train_df):
    """Grid search for every model and feature set, scored by PR-AUC on the same folds.

    Recall, precision and F1 in this table use the default 0.5 threshold; the cost-based
    threshold is compared later in compare_thresholds. Returns the table and the best
    pipeline of each (model, feature set) pair.
    """
    X, y = features_and_target(train_df)
    rows = []
    best = {}
    for model_key, spec in MODEL_SPECS.items():
        for feature_set in FEATURE_SETS:
            search = GridSearchCV(
                build_pipeline(model_key, feature_set),
                param_grid=spec["grid"] or [{}],
                scoring=CV_SCORING,
                refit="pr_auc",
                cv=FOLDS,
                # The random forest already trains its trees on all cores,
                # so its search runs one fit at a time.
                n_jobs=1 if model_key == "rf" else -1,
            )
            search.fit(X, y)
            params = {name.replace("clf__", ""): value for name, value in search.best_params_.items()}
            rows.append(
                {
                    "model": model_key,
                    "label": spec["label"],
                    "feature_set": feature_set,
                    "best_params": json.dumps(params),
                    **cv_summary(search.cv_results_, search.best_index_, CV_SCORING),
                }
            )
            best[(model_key, feature_set)] = search.best_estimator_
    table = pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    return table, best


def with_tuned_threshold(pipeline, fn_cost=DEFAULT_COST_RATIO):
    """Wrap a pipeline so that its decision threshold minimises the cost of errors.

    fit() chooses the threshold on cross-validation folds of the data it gets and then
    refits the pipeline on all of that data.
    """
    return TunedThresholdClassifierCV(
        clone(pipeline),
        scoring=cost_scorer(fn_cost),
        cv=FOLDS,
        thresholds=N_THRESHOLDS,
        refit=True,
        store_cv_results=True,
    )


def prediction_time_ms(model, X, repeats=30):
    """Median time of predicting a single row, in milliseconds."""
    row = X.iloc[[0]]
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def compare_thresholds(train_df, best, fn_cost=DEFAULT_COST_RATIO):
    """Nested cross-validation: each outer fold scores a model whose threshold was tuned
    on the inner folds only.

    This gives honest estimates of recall, false alarms and cost at the cost-based
    threshold, and shows how much the threshold varies between folds.
    """
    X, y = features_and_target(train_df)
    scorers = decision_scorers(fn_cost)
    rows = []
    for (model_key, feature_set), pipeline in best.items():
        if model_key == "dummy":
            continue
        result = cross_validate(
            with_tuned_threshold(pipeline, fn_cost),
            X,
            y,
            cv=FOLDS,
            scoring=scorers,
            return_estimator=True,
            n_jobs=1 if model_key == "rf" else -1,
        )
        thresholds = [model.best_threshold_ for model in result["estimator"]]
        row = {
            "model": model_key,
            "label": MODEL_SPECS[model_key]["label"],
            "feature_set": feature_set,
            "threshold_mean": float(np.mean(thresholds)),
            "threshold_std": float(np.std(thresholds)),
        }
        for metric in scorers:
            values = result[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        row["latency_ms"] = prediction_time_ms(pipeline, X)
        row["interpretability"] = MODEL_SPECS[model_key]["interpretability"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cost_per_1000_mean").reset_index(drop=True)


def fit_final(train_df, best, fn_cost=DEFAULT_COST_RATIO):
    """The selected pipeline with a cost-tuned threshold, trained on the whole training set."""
    X, y = features_and_target(train_df)
    model = with_tuned_threshold(best[(SELECTED_MODEL, SELECTED_FEATURE_SET)], fn_cost)
    model.fit(X, y)
    return model


def cost_sensitivity(train_df, best, ratios=COST_RATIOS):
    """Threshold and cross-validated cost of the selected model for several FN:FP cost ratios.

    Returns the table and the fitted model for each ratio.
    """
    X, y = features_and_target(train_df)
    rows = []
    models = {}
    for ratio in ratios:
        model = with_tuned_threshold(best[(SELECTED_MODEL, SELECTED_FEATURE_SET)], ratio)
        model.fit(X, y)
        models[ratio] = model
        rows.append(
            {
                "cost_ratio": f"{ratio}:1",
                "threshold": float(model.best_threshold_),
                "cv_cost_per_1000": float(-model.best_score_),
            }
        )
    return pd.DataFrame(rows), models


def evaluate_on_test(model, test_df, fn_cost=DEFAULT_COST_RATIO):
    """Metrics of the final model and its threshold on the test set."""
    X, y = features_and_target(test_df)
    probability = model.predict_proba(X)[:, 1]
    return metrics_at_threshold(y, probability, model.best_threshold_, fn_cost=fn_cost)


def training_ranges(train_df):
    """Minimum and maximum of each numeric input in the training data.

    The application warns when an input is outside this range.
    """
    return {
        column: {"min": float(train_df[column].min()), "max": float(train_df[column].max())}
        for column in NUMERIC_FEATURES
    }


def selected_row(table):
    """The row of the selected model and feature set in a comparison table, as a dict."""
    chosen = (table["model"] == SELECTED_MODEL) & (table["feature_set"] == SELECTED_FEATURE_SET)
    return table[chosen].iloc[0].to_dict()


def build_card(model, train_df, test_df, cv_row, threshold_row, test_metrics, sensitivity):
    """Model card: what was trained, on which data, with which threshold and results."""
    return {
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "model": MODEL_SPECS[SELECTED_MODEL]["label"],
        "model_key": SELECTED_MODEL,
        "feature_set": SELECTED_FEATURE_SET,
        "best_params": json.loads(cv_row["best_params"]),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "data_sha256": EXPECTED_SHA256,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "input_features": INPUT_FEATURES,
        "model_features": FEATURE_SETS[SELECTED_FEATURE_SET] + ["type"],
        "training_ranges": training_ranges(train_df),
        "threshold": float(model.best_threshold_),
        "cost_ratio_fn_fp": DEFAULT_COST_RATIO,
        "cost_sensitivity": sensitivity.to_dict(orient="records"),
        "cv_metrics": {
            "pr_auc_mean": cv_row["pr_auc_mean"],
            "pr_auc_std": cv_row["pr_auc_std"],
            "roc_auc_mean": cv_row["roc_auc_mean"],
            "recall_at_threshold_mean": threshold_row["recall_mean"],
            "precision_at_threshold_mean": threshold_row["precision_mean"],
            "fp_per_1000_mean": threshold_row["fp_per_1000_mean"],
            "cost_per_1000_mean": threshold_row["cost_per_1000_mean"],
        },
        "test_metrics": test_metrics,
    }


def save_model(model, card, model_path=MODEL_PATH, card_path=CARD_PATH):
    """Save the model with joblib and the card as JSON.

    The card stores the SHA-256 of the model file, so the application can check that it
    loads exactly this file.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    file_hash = sha256_file(model_path)
    card = {"model_id": file_hash[:12], **card, "model_sha256": file_hash}
    Path(card_path).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    # Step 1: load the data (checksum checked) and split it 80/20 before anything else.
    train_df, test_df = split_train_test(load_raw())

    # Step 2: compare 5 models x 2 feature sets with 5-fold cross-validation (PR-AUC).
    cv_table, best = compare_models(train_df)

    # Step 3: the same models with a cost-based threshold, in nested cross-validation.
    threshold_table = compare_thresholds(train_df, best)

    # Step 4: train the selected model on the whole training set, threshold tuned on its folds.
    model = fit_final(train_df, best)

    # Step 5: how the threshold changes when a missed failure costs 5, 10 or 20 false alarms.
    sensitivity, _ = cost_sensitivity(train_df, best)

    # Step 6: the test set is used once, after every choice has been made.
    test_metrics = evaluate_on_test(model, test_df)

    # Step 7: save the model and its card.
    card = build_card(
        model,
        train_df,
        test_df,
        selected_row(cv_table),
        selected_row(threshold_table),
        test_metrics,
        sensitivity,
    )
    card = save_model(model, card)

    pd.set_option("display.width", 200)
    print(cv_table[["label", "feature_set", "pr_auc_mean", "pr_auc_std", "roc_auc_mean"]])
    print(
        threshold_table[
            ["label", "feature_set", "threshold_mean", "recall_mean",
             "fp_per_1000_mean", "cost_per_1000_mean"]
        ]
    )
    print(sensitivity)
    print(json.dumps(test_metrics, indent=2))
    print(f"Saved {MODEL_PATH} (model_id {card['model_id']})")


if __name__ == "__main__":
    main()
