import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    matthews_corrcoef, balanced_accuracy_score, log_loss, brier_score_loss
)

class ModelEvaluator:
    def __init__(self, model, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[:, 1]
            return (probs >= self.threshold).astype(int)
        else:
            return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        else:
            raise AttributeError("Model does not support probability prediction.")

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        y_pred = self.predict(X)
        if hasattr(self.model, "predict_proba"):
            y_prob = self.predict_proba(X)
        else:
            y_prob = None

        cm = confusion_matrix(y_true, y_pred)
        TP = cm[1, 1]
        TN = cm[0, 0]
        FP = cm[0, 1]
        FN = cm[1, 0]

        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

        results = {
            "y_pred": y_pred,        
            "y_prob": y_prob,
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob) if y_prob is not None else None,
            "mcc": matthews_corrcoef(y_true, y_pred),
            "specificity": specificity,
            "conf_matrix": cm
        }

        if y_prob is not None:
            results["log_loss"] = log_loss(y_true, y_prob)
            results["brier_score"] = brier_score_loss(y_true, y_prob)
        else:
            results["log_loss"] = None
            results["brier_score"] = None

        return results
