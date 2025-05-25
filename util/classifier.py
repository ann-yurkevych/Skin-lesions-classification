import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

from util.evaluation_classifier import ModelEvaluator

import sys
import os
sys.path.append(os.path.abspath(__file__))

class LogisticClassifier: 
    def __init__(self, threshold: float = 0.5):
        """
        Initialize the classifier with a decision threshold.
        """
        self.model = LogisticRegression()  # scikit-learn's logistic regression
        self.threshold = threshold   # custom threshold for classifying probabilities
        self.trained = False # flag to check if model is trained

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the logistic regression model.
        """
        self.model.fit(X, y) # X - feature matrix, y - target vector: each element is label(cancer = 1, non-cancer = 0)
        self.trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels (0 or 1) based on the decision threshold.
        """
        if not self.trained:
            raise ValueError("Model must be trained before prediction.")
        probas = self.model.predict_proba(X)[:, 1]  # probabilities for class 1
        return (probas >= self.threshold).astype(int) # apply threshold

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return the predicted probabilities for class 1.
        """
        if not self.trained:
            raise ValueError("Model must be trained before probability prediction.")
        return self.model.predict_proba(X)

def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
    """
    Evaluate the model on a test set and return all key metrics.
    """
    y_pred = self.predict(X)             # Predict class labels (0 or 1)
    y_prob = self.predict_proba(X)       # Predict probabilities for both classes

    return {
        "accuracy": accuracy_score(y_true, y_pred),       # Proportion of correct predictions
        "precision": precision_score(y_true, y_pred),     # How many predicted cancers were truly cancer
        "recall": recall_score(y_true, y_pred),           # How many actual cancers were detected
        "f1_score": f1_score(y_true, y_pred),             # Harmonic mean of precision and recall
        "roc_auc": roc_auc_score(y_true, y_prob),         # Area under ROC curve (ranking ability)
        "conf_matrix": confusion_matrix(y_true, y_pred)   # Matrix: TP, FP, FN, TN
    }
    
class RandomForestClassifierWrapper:
    def __init__(self, n_estimators: int = 100, max_depth: int = None, random_state: int = 42):
        """
        Initializes a Random Forest classifier with optional parameters.
        - n_estimators: number of decision trees in the forest
        - max_depth: maximum depth of each tree (None = full depth)
        - random_state: ensures repeatable results
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        self.is_trained = False  # Track whether model is trained

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Trains the Random Forest on feature matrix X and labels y.
        """
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts class labels using trained model.
        Raises error if model isn't trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns probabilities for both classes (columns 0 and 1).
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before probability prediction.")
        return self.model.predict_proba(X)

    def get_model(self):
        """
        Returns the underlying scikit-learn model (for advanced use).
        """
        return self.model


class FeatureBasedCancerClassifier:
    def __init__(self, df, feature_cols, diagnostic_col='diagnostic', cancer_labels=None, test_size=0.2, random_state=42):
        """
        df: DataFrame with features and labels
        feature_cols: List of column names for extracted features
        diagnostic_col: Name of column containing diagnostic labels
        cancer_labels: List of labels considered cancerous
        """
        self.df = df.copy()
        self.feature_cols = feature_cols
        self.diagnostic_col = diagnostic_col
        self.test_size = test_size
        self.random_state = random_state
        self.cancer_labels = cancer_labels if cancer_labels else ['MEL', 'BCC', 'SCC'] 
        self.scaler = StandardScaler() # built-in function for scalling cancer_labels 

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self._prepare_data()

    def _prepare_data(self):
        self.df['binary_label'] = self.df[self.diagnostic_col].apply(lambda d: 1 if d in self.cancer_labels else 0) # labelling cancers as 1
        imputer = SimpleImputer(strategy='mean') # if the column is empty -> replace with mean() value
        X = imputer.fit_transform(self.df[self.feature_cols])
        y = self.df['binary_label'].values
        X_scaled = self.scaler.fit_transform(X)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_scaled, y, test_size=self.test_size, stratify=y, random_state=self.random_state
        )

    def evaluate_model(self, model_class, model_name="Model", **kwargs):
        """
        model_class: Your classifier class (e.g., LogisticClassifier)
        model_name: Descriptive name for output
        kwargs: Parameters passed to the model class (e.g., threshold=0.5)
        """
        model = model_class(**kwargs)
        model.fit(self.X_train, self.y_train)

        evaluator = ModelEvaluator(model, threshold=kwargs.get("threshold", 0.5))
        results = evaluator.evaluate(self.X_test, self.y_test)

        print(f"\n{model_name} Metrics:")
        for k, v in results.items():
            print(f"{k}: {v}")
        return results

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
