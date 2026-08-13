import json
import time
import numpy as np


class ActivationClassifier:
    def __init__(self):
        self.weights = None
        self.bias = 0.0
        self.feature_mean = None
        self.feature_std = None
        self.trained_at = None
        self.train_accuracy = None
        self.val_accuracy = None
        self.n_train_samples = None

    def _normalize(self, X):
        return (X - self.feature_mean) / self.feature_std

    def train(self, X, y, lr=0.15, epochs=400, l2=0.001, val_split=0.2, seed=7):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        X, y = X[idx], y[idx]

        n_val = max(1, int(len(X) * val_split))
        X_val, y_val = X[:n_val], y[:n_val]
        X_train, y_train = X[n_val:], y[n_val:]

        self.feature_mean = X_train.mean(axis=0)
        self.feature_std = X_train.std(axis=0)
        self.feature_std[self.feature_std < 1e-8] = 1e-8

        Xn = self._normalize(X_train)
        n, d = Xn.shape
        self.weights = np.zeros(d)
        self.bias = 0.0

        for _ in range(epochs):
            z = Xn @ self.weights + self.bias
            p = 1.0 / (1.0 + np.exp(-z))
            grad_w = (Xn.T @ (p - y_train)) / n + l2 * self.weights
            grad_b = np.mean(p - y_train)
            self.weights -= lr * grad_w
            self.bias -= lr * grad_b

        train_pred = (self._normalize(X_train) @ self.weights + self.bias) > 0
        self.train_accuracy = float(np.mean(train_pred == y_train.astype(bool)))

        if len(X_val) > 0:
            val_pred = (self._normalize(X_val) @ self.weights + self.bias) > 0
            self.val_accuracy = float(np.mean(val_pred == y_val.astype(bool)))
        else:
            self.val_accuracy = None

        self.trained_at = time.time()
        self.n_train_samples = int(n)

    def predict_proba(self, feature_vector):
        if self.weights is None:
            return 0.0
        x = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
        xn = (x - self.feature_mean) / self.feature_std
        z = xn @ self.weights + self.bias
        return float(1.0 / (1.0 + np.exp(-z[0])))

    def feature_importance(self):
        if self.weights is None:
            return {}
        from features import FEATURE_NAMES
        return dict(zip(FEATURE_NAMES, self.weights.tolist()))

    def to_dict(self):
        return {
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "trained_at": self.trained_at,
            "train_accuracy": self.train_accuracy,
            "val_accuracy": self.val_accuracy,
            "n_train_samples": self.n_train_samples,
        }

    def from_dict(self, payload):
        self.weights = np.array(payload["weights"])
        self.bias = payload["bias"]
        self.feature_mean = np.array(payload["feature_mean"])
        self.feature_std = np.array(payload["feature_std"])
        self.trained_at = payload.get("trained_at")
        self.train_accuracy = payload.get("train_accuracy")
        self.val_accuracy = payload.get("val_accuracy")
        self.n_train_samples = payload.get("n_train_samples")

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def load(self, path):
        with open(path, "r") as f:
            self.from_dict(json.load(f))


class ProbabilitySmoother:
    # raw classifier output flickers sample to sample near the decision
    # boundary, which if fed straight into the state machine causes the
    # motor to chatter on/off during marginal contractions. exponential
    # smoothing on the probability itself, before any thresholding,
    # fixes that without adding much lag
    def __init__(self, alpha):
        self.alpha = alpha
        self.value = 0.0
        self._initialized = False

    def update(self, raw_prob):
        if not self._initialized:
            self.value = raw_prob
            self._initialized = True
        else:
            self.value += self.alpha * (raw_prob - self.value)
        return self.value

    def reset(self):
        self.value = 0.0
        self._initialized = False
