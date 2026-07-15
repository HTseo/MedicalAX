"""
sklearn 호환(.fit/.predict/.predict_proba) 래퍼 모음.
- IdentityScaler: 스케일링 없음(passthrough) 옵션용.
- TorchMLPClassifier: PyTorch 기반 MLP를 sklearn 모델처럼 사용.
- ManualVotingEnsemble / ManualStackingEnsemble: 이미 학습된 모델들을 재학습 없이 결합.

이 파일은 pickle로 저장/로드되는 객체들의 클래스 정의를 담고 있으므로,
학습 시(subprocess)와 추론 시(FastAPI 프로세스) 양쪽에서 동일한 모듈 경로
(`ml_wrappers`)로 import 가능해야 한다. 따라서 리포지토리 루트에 위치시킨다.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from torch.utils.data import DataLoader, TensorDataset


class IdentityScaler:
    """스케일러 미적용(전처리 없음) 옵션을 위한 no-op 스케일러."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)

    def fit_transform(self, X, y=None):
        return self.transform(X)


class TorchMLPNet(nn.Module):
    def __init__(self, input_dim, hidden_sizes, n_classes, dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """PyTorch MLP를 sklearn 스타일(.fit/.predict/.predict_proba)로 감싼 분류기.
    BaseEstimator를 상속해 get_params/set_params를 자동 제공 — cross_val_score
    등 sklearn의 clone()을 쓰는 API와 호환되도록 하기 위함(생성자 인자를 그대로
    self.<인자명>에 저장해야 하는 BaseEstimator 규약을 따름)."""

    def __init__(
        self,
        hidden_sizes=(128, 64),
        lr=1e-3,
        epochs=100,
        batch_size=16,
        weight_decay=1e-4,
        dropout=0.2,
        class_weight="balanced",
        random_state=42,
    ):
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.class_weight = class_weight
        self.random_state = random_state
        self.model = None
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y)

        torch.manual_seed(self.random_state)
        n_classes = len(self.classes_)
        self.model = TorchMLPNet(X.shape[1], self.hidden_sizes, n_classes, self.dropout)

        weight = None
        if self.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_class_weight

            w = compute_class_weight("balanced", classes=self.classes_, y=y)
            weight = torch.tensor(w, dtype=torch.float32)

        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


class ManualVotingEnsemble:
    """이미 학습된 모델들의 predict_proba를 (가중) 평균해 예측하는 soft-voting 앙상블."""

    def __init__(self, base_models: dict, weights=None):
        self.base_models = base_models  # {표시이름: 학습된 모델 객체}
        self.weights = weights  # base_models 순서에 대응하는 가중치 리스트, None이면 동일 가중치

    def predict_proba(self, X):
        probs = [m.predict_proba(X) for m in self.base_models.values()]
        return np.average(probs, axis=0, weights=self.weights)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


class ManualStackingEnsemble:
    """이미 학습된 base 모델들의 predict_proba를 이어붙여 메타모델(LogisticRegression)을 학습."""

    def __init__(self, base_models: dict, meta_model=None):
        self.base_models = base_models
        if meta_model is None:
            from sklearn.linear_model import LogisticRegression

            meta_model = LogisticRegression(max_iter=1000)
        self.meta_model = meta_model

    def _meta_features(self, X):
        return np.hstack([m.predict_proba(X) for m in self.base_models.values()])

    def fit_meta(self, X_train_scaled, y_train_encoded):
        self.meta_model.fit(self._meta_features(X_train_scaled), y_train_encoded)
        return self

    def predict_proba(self, X):
        return self.meta_model.predict_proba(self._meta_features(X))

    def predict(self, X):
        return self.meta_model.predict(self._meta_features(X))
