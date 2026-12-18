from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "six_city_all_areas_demo_dataset.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.joblib"
FEATURES = [
    "avg_speed_kmph",
    "free_flow_speed_kmph_reference",
    "hour",
    "day_of_week",
    "rainfall_mm_synthetic",
    "vehicle_count_estimated",
]
TARGET = "congestion_level"
CLASS_ORDER = ["Low", "Medium", "High"]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def build_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Training dataset is missing columns: {', '.join(missing_columns)}")

    training_data = data[required_columns].dropna()
    if training_data.empty:
        raise ValueError("Training dataset has no complete feature and label rows.")

    raw_features = training_data[FEATURES]
    raw_labels = training_data[TARGET].astype(str)

    # Stratified split before any preprocessing or fitting to prevent data leakage.
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        raw_features,
        raw_labels,
        test_size=TEST_SIZE,
        stratify=raw_labels,
        random_state=RANDOM_STATE,
    )

    split_encoder = LabelEncoder()
    y_train = split_encoder.fit_transform(y_train_raw)
    y_test = split_encoder.transform(y_test_raw)

    eval_models = build_models()
    cross_validation = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    cv_metrics = {}
    test_metrics = {}
    test_predictions_by_model = {}

    for name, model in eval_models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cross_validation,
            scoring={
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
            },
            n_jobs=1,
        )
        cv_metrics[name] = {
            "accuracy": float(scores["test_accuracy"].mean()),
            "balanced_accuracy": float(scores["test_balanced_accuracy"].mean()),
        }

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_predictions_by_model[name] = y_pred
        test_metrics[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        }

    selected_model_name = max(
        cv_metrics,
        key=lambda name: cv_metrics[name]["balanced_accuracy"],
    )

    ordered_labels = [
        label for label in CLASS_ORDER if label in set(split_encoder.classes_)
    ]
    ordered_indices = split_encoder.transform(ordered_labels)
    selected_test_preds = test_predictions_by_model[selected_model_name]

    cm = confusion_matrix(y_test, selected_test_preds, labels=ordered_indices)
    report_dict = classification_report(
        y_test,
        selected_test_preds,
        labels=ordered_indices,
        target_names=ordered_labels,
        output_dict=True,
        zero_division=0,
    )
    classification_report_summary = {
        label: {
            "precision": float(report_dict[label]["precision"]),
            "recall": float(report_dict[label]["recall"]),
            "f1_score": float(report_dict[label]["f1-score"]),
            "support": int(report_dict[label]["support"]),
        }
        for label in ordered_labels
    }
    macro_avg = {
        "precision": float(report_dict["macro avg"]["precision"]),
        "recall": float(report_dict["macro avg"]["recall"]),
        "f1_score": float(report_dict["macro avg"]["f1-score"]),
        "support": int(report_dict["macro avg"]["support"]),
    }
    weighted_avg = {
        "precision": float(report_dict["weighted avg"]["precision"]),
        "recall": float(report_dict["weighted avg"]["recall"]),
        "f1_score": float(report_dict["weighted avg"]["f1-score"]),
        "support": int(report_dict["weighted avg"]["support"]),
    }

    # Fit final production models on the full dataset using the established workflow.
    label_encoder = LabelEncoder()
    full_labels = label_encoder.fit_transform(raw_labels)
    models = build_models()
    for model in models.values():
        model.fit(raw_features, full_labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": models[selected_model_name],
            "models": models,
            "model_name": selected_model_name,
            "model_metrics": cv_metrics,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "split_info": {
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "total_samples": int(len(training_data)),
                "test_size": TEST_SIZE,
                "stratified": True,
                "random_state": RANDOM_STATE,
            },
            "confusion_matrix": {
                "labels": ordered_labels,
                "matrix": cm.tolist(),
            },
            "classification_report": {
                "per_class": classification_report_summary,
                "macro_avg": macro_avg,
                "weighted_avg": weighted_avg,
            },
            "features": FEATURES,
            "classes": label_encoder.classes_.tolist(),
        },
        MODEL_PATH,
    )
    print("Three-fold stratified cross-validation results (training split):")
    for name, metrics in cv_metrics.items():
        print(
            f"  {name}: accuracy={metrics['accuracy']:.3f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.3f}"
        )
    print("Independent stratified test-set results (20% holdout):")
    for name, metrics in test_metrics.items():
        print(
            f"  {name}: accuracy={metrics['accuracy']:.3f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.3f}"
        )
    print(f"Selected {selected_model_name} using highest CV balanced accuracy.")
    print(f"Trained on {len(training_data)} samples and saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
