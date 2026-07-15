"""
COVID-19 음성 분류 모델 학습 스크립트
5개 알고리즘 비교 → 최고 모델 저장
"""
import os
import json
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, roc_auc_score, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_PATH = os.path.join(BASE_DIR, "data", "features", "features.csv")
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
TEST_DIR = os.path.join(BASE_DIR, "data", "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

for d in [TRAIN_DIR, TEST_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def load_and_split_data():
    """특징 데이터 로드 및 학습/테스트 분할"""
    df = pd.read_csv(FEATURES_PATH)
    df = df.dropna(axis=1, how="all")
    df = df.fillna(0)

    label_col = "covid_status"
    id_col = "id"
    feature_cols = [c for c in df.columns if c not in [id_col, label_col]]

    X = df[feature_cols].values
    y = df[label_col].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y_encoded, df.index, test_size=0.2, random_state=42, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 학습/테스트 데이터 저장
    train_df = df.iloc[idx_train]
    test_df = df.iloc[idx_test]
    train_df.to_csv(os.path.join(TRAIN_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(TEST_DIR, "test.csv"), index=False)

    # scaler & encoder 저장
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    return X_train, X_test, y_train, y_test, le, feature_cols


def get_models():
    """학습할 모델 5종 반환"""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            random_state=42, verbose=-1, class_weight="balanced",
        ),
        "SVM": SVC(
            kernel="rbf", C=10, gamma="scale", probability=True,
            random_state=42, class_weight="balanced",
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced",
        ),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test, le, feature_cols):
    """모든 모델 학습, 평가, 저장"""
    models = get_models()
    results = {}
    classes = le.classes_
    n_classes = len(classes)

    # --- Confusion Matrix Figure ---
    fig_cm, axes_cm = plt.subplots(2, 3, figsize=(18, 12))
    axes_cm = axes_cm.flatten()

    # --- ROC Curve Figure ---
    fig_roc, ax_roc = plt.subplots(1, 1, figsize=(10, 8))

    best_f1 = -1
    best_name = None

    for i, (name, model) in enumerate(models.items()):
        print(f"\n{'='*50}")
        print(f"학습 중: {name}")
        print(f"{'='*50}")

        # 학습
        model.fit(X_train, y_train)

        # 예측
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        # 지표 계산
        acc = accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average="weighted")
        f1_macro = f1_score(y_test, y_pred, average="macro")

        report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted")

        results[name] = {
            "accuracy": round(acc, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_macro, 4),
            "cv_f1_mean": round(np.mean(cv_scores), 4),
            "cv_f1_std": round(np.std(cv_scores), 4),
            "classification_report": report,
        }

        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1 (weighted): {f1_w:.4f}")
        print(f"  CV F1 mean: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

        # 모델 저장
        model_path = os.path.join(MODELS_DIR, f"{name.lower().replace(' ', '_')}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        if f1_w > best_f1:
            best_f1 = f1_w
            best_name = name

        # Confusion Matrix 시각화
        ax = axes_cm[i]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=classes, yticklabels=classes)
        ax.set_title(f"{name}\nAcc={acc:.3f} F1={f1_w:.3f}", fontsize=11)
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")

        # ROC Curve
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_test_bin, y_prob[:, 1])
            roc_auc_val = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_val:.3f})")
        else:
            # macro average ROC
            fpr_all, tpr_all = [], []
            for cls_idx in range(n_classes):
                if y_test_bin[:, cls_idx].sum() > 0:
                    fpr_c, tpr_c, _ = roc_curve(y_test_bin[:, cls_idx], y_prob[:, cls_idx])
                    fpr_all.append(fpr_c)
                    tpr_all.append(tpr_c)
            # micro-average
            fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
            roc_auc_val = auc(fpr_micro, tpr_micro)
            ax_roc.plot(fpr_micro, tpr_micro, label=f"{name} (AUC={roc_auc_val:.3f})")

    # 빈 subplot 제거
    if len(models) < len(axes_cm):
        for j in range(len(models), len(axes_cm)):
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

    # 최고 모델 복사 저장
    best_model_src = os.path.join(MODELS_DIR, f"{best_name.lower().replace(' ', '_')}.pkl")
    best_model_dst = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(best_model_src, "rb") as f:
        best_model = pickle.load(f)
    with open(best_model_dst, "wb") as f:
        pickle.dump(best_model, f)

    # Feature Importance (Random Forest 기준)
    rf_model = models["Random Forest"]
    if hasattr(rf_model, "feature_importances_"):
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[-20:]
        fig_fi, ax_fi = plt.subplots(figsize=(10, 8))
        ax_fi.barh(range(len(indices)), importances[indices], align="center")
        ax_fi.set_yticks(range(len(indices)))
        ax_fi.set_yticklabels([feature_cols[i] for i in indices], fontsize=8)
        ax_fi.set_title("Feature Importance (Top 20) - Random Forest")
        ax_fi.set_xlabel("Importance")
        fig_fi.tight_layout()
        fig_fi.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
        plt.close(fig_fi)

    # 모델 비교 테이블 저장
    comparison = pd.DataFrame(results).T
    comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))

    # JSON 결과 저장
    json_results = {}
    for name, res in results.items():
        json_results[name] = {k: v for k, v in res.items() if k != "classification_report"}
    with open(os.path.join(RESULTS_DIR, "classification_reports.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # 모델 비교 Bar Chart
    fig_bar, ax_bar = plt.subplots(figsize=(12, 6))
    model_names = list(results.keys())
    metrics = ["accuracy", "f1_weighted", "f1_macro", "cv_f1_mean"]
    x = np.arange(len(model_names))
    width = 0.18
    for j, metric in enumerate(metrics):
        vals = [results[m][metric] for m in model_names]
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

    return results, best_name


def main():
    print("=" * 60)
    print("COVID-19 음성 분류 모델 학습 시작")
    print("=" * 60)

    X_train, X_test, y_train, y_test, le, feature_cols = load_and_split_data()
    print(f"학습 데이터: {X_train.shape[0]}명, 테스트: {X_test.shape[0]}명")
    print(f"특징 수: {X_train.shape[1]}개")
    print(f"클래스: {list(le.classes_)}")

    results, best_name = train_and_evaluate(X_train, X_test, y_train, y_test, le, feature_cols)

    print(f"\n{'='*60}")
    print(f"최고 모델: {best_name} (F1={results[best_name]['f1_weighted']:.4f})")
    print(f"결과 저장: {RESULTS_DIR}")
    print(f"모델 저장: {MODELS_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
