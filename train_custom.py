"""
파라미터화된 학습 스크립트 (train.py의 커스텀 버전).
사용법: python train_custom.py <config.json 경로>

config.json 형식:
{
  "target_column": "covid_status",
  "feature_columns": ["breathing_deep__mfcc_1_mean", ...],   // 서버에서 이미 해석된 실제 컬럼 목록
  "feature_groups_selected": ["breathing_deep", "age", ...], // 원본 체크박스 키(메타데이터 기록용)
  "scaler": "standard" | "minmax" | "robust" | "none",
  "test_size": 0.2,
  "algorithms": ["random_forest", "xgboost", ...],
  "mlp_hidden_sizes": [128, 64] | null,
  "mlp_epochs": 100 | null
}

train.py(고정 파이프라인)는 이 스크립트와 별개로 그대로 유지된다.
"""
import json
import os
import pickle
import sys
import warnings
from datetime import datetime

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, auc, classification_report, confusion_matrix, f1_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler, label_binarize

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from algorithm_registry import ALGORITHM_DISPLAY_NAMES, get_model_instance  # noqa: E402
from ml_wrappers import IdentityScaler  # noqa: E402

FEATURES_PATH = os.path.join(BASE_DIR, "data", "features", "features.csv")
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
TEST_DIR = os.path.join(BASE_DIR, "data", "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

for d in [TRAIN_DIR, TEST_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

SCALER_REGISTRY = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "none": IdentityScaler,
}


def wipe_models_dir():
    """이전 학습의 .pkl을 모두 지운다. X/Y/전처리가 바뀌면 이전 모델은
    새 scaler.pkl/feature_columns.pkl과 더 이상 호환되지 않으므로 반드시 필요."""
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".pkl"):
            os.remove(os.path.join(MODELS_DIR, fname))


def load_and_split_data(cfg):
    df = pd.read_csv(FEATURES_PATH)
    df = df.dropna(axis=1, how="all")
    df = df.fillna(0)

    target_column = cfg["target_column"]
    feature_cols = cfg["feature_columns"]

    X = df[feature_cols].values
    y = df[target_column].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    try:
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y_encoded, df.index, test_size=cfg["test_size"], random_state=42, stratify=y_encoded
        )
        stratified = True
    except ValueError:
        print("경고: 일부 클래스 표본이 너무 적어 stratified split이 불가능합니다 → 일반 분할로 대체합니다.")
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y_encoded, df.index, test_size=cfg["test_size"], random_state=42
        )
        stratified = False

    scaler = SCALER_REGISTRY[cfg["scaler"]]()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    train_df = df.iloc[idx_train]
    test_df = df.iloc[idx_test]
    train_df.to_csv(os.path.join(TRAIN_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(TEST_DIR, "test.csv"), index=False)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    return X_train, X_test, y_train, y_test, le, stratified, len(train_df), len(test_df)


def train_and_evaluate(X_train, X_test, y_train, y_test, le, feature_cols, cfg):
    algorithms = cfg["algorithms"]
    class_names = [str(c) for c in le.classes_]
    n_classes = len(class_names)

    n_cols = 3
    n_rows = (len(algorithms) + n_cols - 1) // n_cols
    fig_cm, axes_cm = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 6 * n_rows), squeeze=False)
    axes_cm = axes_cm.flatten()

    fig_roc, ax_roc = plt.subplots(1, 1, figsize=(10, 8))

    train_class_counts = pd.Series(y_train).value_counts()
    cv_splits = int(min(5, train_class_counts.min()))

    results = {}
    best_f1 = -1
    best_name = None
    best_key = None

    for i, key in enumerate(algorithms):
        name = ALGORITHM_DISPLAY_NAMES[key]
        print(f"학습 중: {name}")
        model = get_model_instance(key, cfg.get("mlp_hidden_sizes"), cfg.get("mlp_epochs"))
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average="weighted")
        f1_macro = f1_score(y_test, y_pred, average="macro")
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        if cv_splits >= 2:
            cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted")
            cv_mean, cv_std = round(float(np.mean(cv_scores)), 4), round(float(np.std(cv_scores)), 4)
        else:
            print(f"  경고: 학습 데이터의 최소 클래스 표본이 {cv_splits}개뿐이라 교차검증을 건너뜁니다.")
            cv_mean, cv_std = None, None

        results[name] = {
            "accuracy": round(float(acc), 4),
            "f1_weighted": round(float(f1_w), 4),
            "f1_macro": round(float(f1_macro), 4),
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
            "classification_report": report,
        }

        with open(os.path.join(MODELS_DIR, f"{key}.pkl"), "wb") as f:
            pickle.dump(model, f)

        if f1_w > best_f1:
            best_f1 = f1_w
            best_name = name
            best_key = key

        ax = axes_cm[i]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=class_names, yticklabels=class_names)
        ax.set_title(f"{name}\nAcc={acc:.3f} F1={f1_w:.3f}", fontsize=11)
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")

        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_test_bin, y_prob[:, 1])
            roc_auc_val = auc(fpr, tpr)
        else:
            fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
            roc_auc_val = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_val:.3f})")

    for j in range(len(algorithms), len(axes_cm)):
        fig_cm.delaxes(axes_cm[j])

    fig_cm.suptitle("Confusion Matrix - 모델별 비교", fontsize=14, fontweight="bold")
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve - 모델별 비교")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig_roc)

    best_model_dst = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(os.path.join(MODELS_DIR, f"{best_key}.pkl"), "rb") as f:
        best_model = pickle.load(f)
    with open(best_model_dst, "wb") as f:
        pickle.dump(best_model, f)

    fi_path = os.path.join(RESULTS_DIR, "feature_importance.png")
    if "random_forest" in algorithms:
        with open(os.path.join(MODELS_DIR, "random_forest.pkl"), "rb") as f:
            rf_model = pickle.load(f)
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[-20:]
        fig_fi, ax_fi = plt.subplots(figsize=(10, 8))
        ax_fi.barh(range(len(indices)), importances[indices], align="center")
        ax_fi.set_yticks(range(len(indices)))
        ax_fi.set_yticklabels([feature_cols[i] for i in indices], fontsize=8)
        ax_fi.set_title("Feature Importance (Top 20) - Random Forest")
        ax_fi.set_xlabel("Importance")
        fig_fi.tight_layout()
        fig_fi.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close(fig_fi)
    elif os.path.exists(fi_path):
        os.remove(fi_path)  # RF를 이번에 학습하지 않았다면 이전 그림이 최신 모델 세트와 안 맞으므로 제거

    comparison = pd.DataFrame(results).T
    comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))

    with open(os.path.join(RESULTS_DIR, "classification_reports.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    fig_bar, ax_bar = plt.subplots(figsize=(12, 6))
    model_names = list(results.keys())
    metrics = ["accuracy", "f1_weighted", "f1_macro", "cv_f1_mean"]
    x = np.arange(len(model_names))
    width = 0.18
    for j, metric in enumerate(metrics):
        vals = [results[m][metric] or 0 for m in model_names]
        ax_bar.bar(x + j * width, vals, width, label=metric)
    ax_bar.set_xticks(x + width * 1.5)
    ax_bar.set_xticklabels(model_names, rotation=15)
    ax_bar.set_ylim(0, 1.1)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title("모델별 성능 비교")
    ax_bar.legend()
    fig_bar.tight_layout()
    fig_bar.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig_bar)

    return best_name, class_names


def main():
    config_path = sys.argv[1]
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print("=" * 60)
    print("커스텀 모델 학습 시작")
    print(
        f"타깃: {cfg['target_column']} / 특징 수: {len(cfg['feature_columns'])} / "
        f"스케일러: {cfg['scaler']} / 알고리즘: {cfg['algorithms']}"
    )
    print("=" * 60)

    wipe_models_dir()

    X_train, X_test, y_train, y_test, le, stratified, train_count, test_count = load_and_split_data(cfg)

    best_name, class_names = train_and_evaluate(X_train, X_test, y_train, y_test, le, cfg["feature_columns"], cfg)

    metadata = {
        "target_column": cfg["target_column"],
        "class_labels": class_names,
        "feature_groups_selected": cfg.get("feature_groups_selected", []),
        "scaler_type": cfg["scaler"],
        "test_size": cfg["test_size"],
        "algorithms_trained": cfg["algorithms"],
        "trained_at": datetime.now().isoformat(),
        "row_counts": {"train": train_count, "test": test_count},
        "stratified_split": stratified,
        "final_model": None,
        "ensembles": [],
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"최고 모델: {best_name}")
    print("완료!")


if __name__ == "__main__":
    main()
