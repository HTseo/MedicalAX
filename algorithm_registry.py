"""
알고리즘 키(파일명에도 쓰이는 snake_case) <-> 표시 이름 매핑의 단일 소스.

기존 train.py는 "XGBoost"/"LightGBM"/"SVM" 같은 표시 이름으로 classification_reports.json을
쓰지만, ml_assets.py는 파일명(xgboost.pkl 등)에서 `.title()`로 표시 이름을 역산해
"Xgboost"/"Svm"처럼 다르게 표시되는 불일치가 있었다. 이 레지스트리를 양쪽이 공유하면
학습 시 쓰는 이름과 추론 드롭다운에 뜨는 이름이 항상 일치한다.
"""

ALGORITHM_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "svm": "SVM",
    "logistic_regression": "Logistic Regression",
    "mlp": "PyTorch MLP",
}

ALGORITHMS = list(ALGORITHM_DISPLAY_NAMES.keys())


def display_name_for_file(filename: str) -> str:
    """모델 파일명(확장자 유무 무관)에서 표시 이름을 구한다.
    알려진 알고리즘 키면 레지스트리 이름을, 아니면(앙상블/best_model 등) 기존처럼
    언더스코어->공백 title-case로 대체한다."""
    key = filename[:-4] if filename.endswith(".pkl") else filename
    if key in ALGORITHM_DISPLAY_NAMES:
        return ALGORITHM_DISPLAY_NAMES[key]
    return key.replace("_", " ").title()


def get_model_instance(key: str, mlp_hidden_sizes=None, mlp_epochs=None):
    """학습되지 않은 모델 인스턴스를 반환한다."""
    if key == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    if key == "xgboost":
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss", verbosity=0
        )
    if key == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42, verbose=-1, class_weight="balanced"
        )
    if key == "svm":
        from sklearn.svm import SVC

        return SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42, class_weight="balanced")
    if key == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    if key == "mlp":
        from ml_wrappers import TorchMLPClassifier

        return TorchMLPClassifier(
            hidden_sizes=tuple(mlp_hidden_sizes) if mlp_hidden_sizes else (128, 64),
            epochs=mlp_epochs or 100,
        )
    raise ValueError(f"알 수 없는 알고리즘 키: {key}")
