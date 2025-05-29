# ===============================
# 1. Data Loading & Preprocessing
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
from sklearn.metrics import roc_curve, auc, roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from util.classifier import (
    FeatureBasedCancerClassifier,
    LogisticClassifier,
    RandomForestClassifierWrapper,
    KNNClassifier
)

# Load and filter features
df = pd.read_csv(r"C:\Users\maleneck\OneDrive - ITU\Documents\GitHub\2025-FYP-groupX-ray-Tetra\result\result_extended_final.csv")
baseline_features = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate', 'diagnostic']
extended_features = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate', 'Pigment_network','Irregular_pigmentation', 'diagnostic']
df = df[extended_features]
#df=df[baseline_features]

print(df['diagnostic'].value_counts())


# Feature selection
feature_cols = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate', 'Pigment_network','Irregular_pigmentation']
#feature_cols = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate']

clf = FeatureBasedCancerClassifier(
    df,
    feature_cols=feature_cols,
    diagnostic_col='diagnostic'
)

# ===============================
# 2. Model Evaluation
# ===============================
log_results = clf.evaluate_model(LogisticClassifier, model_name="Logistic Regression", threshold=0.5)
rf_results = clf.evaluate_model(RandomForestClassifierWrapper, model_name="Random Forest", n_estimators=100, max_depth=None)
knn_results = clf.evaluate_model(KNNClassifier, model_name="KNN", n_neighbors=5)

# ===============================
# 3. Metric Comparison Plot
# ===============================
results = {
    'Logistic Regression': log_results,
    'Random Forest': rf_results,
    'KNN': knn_results
}

metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
model_names = list(results.keys())
metric_data = {metric: [results[model][metric] for model in model_names] for metric in metrics_to_plot}

x = range(len(model_names))
width = 0.15
plt.figure(figsize=(10, 6))

for i, metric in enumerate(metrics_to_plot):
    plt.bar([p + (i - 2)*width for p in x], metric_data[metric], width, label=metric)

plt.xticks(x, model_names)
plt.ylabel("Score")
plt.title("Model Performance Metrics")
plt.ylim(0, 1)
plt.legend()
plt.grid(True, axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# ===============================
# 4. Confusion Matrix Heatmaps
# ===============================
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

sns.heatmap(log_results['conf_matrix'], annot=True, fmt='d', cmap='Blues', ax=axs[0])
axs[0].set_title('Logistic Regression')
axs[0].set_xlabel('Predicted')
axs[0].set_ylabel('Actual')

sns.heatmap(rf_results['conf_matrix'], annot=True, fmt='d', cmap='Greens', ax=axs[1])
axs[1].set_title('Random Forest')
axs[1].set_xlabel('Predicted')
axs[1].set_ylabel('Actual')

sns.heatmap(knn_results['conf_matrix'], annot=True, fmt='d', cmap='Oranges', ax=axs[2])
axs[2].set_title('KNN')
axs[2].set_xlabel('Predicted')
axs[2].set_ylabel('Actual')

plt.tight_layout()
plt.show()

# ===============================
# 5. ROC Curve for KNN, Logical Regression and Random Forest
# ===============================


y_true = clf.y_test  # true labels (same for all)

# Get FPR, TPR and AUC for each model
fpr_knn, tpr_knn, _ = roc_curve(y_true, knn_results['y_prob'])
roc_auc_knn = auc(fpr_knn, tpr_knn)

fpr_logreg, tpr_logreg, _ = roc_curve(y_true, log_results['y_prob'])
roc_auc_logreg = auc(fpr_logreg, tpr_logreg)

fpr_rf, tpr_rf, _ = roc_curve(y_true, rf_results['y_prob'])
roc_auc_rf = auc(fpr_rf, tpr_rf)

# Plotting
plt.figure(figsize=(10, 7))
plt.plot(fpr_knn, tpr_knn, lw=2, label=f'KNN (AUC = {roc_auc_knn:.2f})')
plt.plot(fpr_logreg, tpr_logreg, lw=2, label=f'Logistic Regression (AUC = {roc_auc_logreg:.2f})')
plt.plot(fpr_rf, tpr_rf, lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.2f})')

plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for All Models')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()


# ===============================
# 6.1 KNN Tuning: AUC vs. k and Accuracy vs. k
# ===============================
train_auc, val_auc = [], []
train_acc, val_acc = [], []

for k in range(1, 16):
    knn = KNNClassifier(n_neighbors=k)
    knn.fit(clf.X_train, clf.y_train)
    train_pred = knn.predict(clf.X_train)
    val_pred = knn.predict(clf.X_test)
    train_auc.append(roc_auc_score(clf.y_train, train_pred))
    val_auc.append(roc_auc_score(clf.y_test, val_pred))
    train_acc.append(knn.model.score(clf.X_train, clf.y_train))
    val_acc.append(knn.model.score(clf.X_test, clf.y_test))

#AUC
plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_auc, label='Train AUC')
plt.plot(range(1, 16), val_auc, label='Test AUC')
plt.xlabel("k")
plt.ylabel("AUC")
plt.title("KNN: AUC vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()

# Accuracy
plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_acc, label='Train Accuracy')
plt.plot(range(1, 16), val_acc, label='Test Accuracy')
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("KNN: Accuracy vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 6.2. Random Forest Tuning: AUC vs. number of trees and Accuracy vs number of trees
# ===============================
from util.classifier import RandomForestClassifierWrapper

n_estimators_range = range(10, 210, 10)
train_auc_rf, val_auc_rf = [], []
train_acc_rf, val_acc_rf = [], []

for n in n_estimators_range:
    rf = RandomForestClassifierWrapper(n_estimators=n)
    rf.fit(clf.X_train, clf.y_train)
    train_pred = rf.predict(clf.X_train)
    val_pred = rf.predict(clf.X_test)

    train_auc_rf.append(roc_auc_score(clf.y_train, train_pred))
    val_auc_rf.append(roc_auc_score(clf.y_test, val_pred))
    train_acc_rf.append(rf.model.score(clf.X_train, clf.y_train))
    val_acc_rf.append(rf.model.score(clf.X_test, clf.y_test))

# AUC plot
plt.figure(figsize=(10, 5))
plt.plot(n_estimators_range, train_auc_rf, label='Train AUC')
plt.plot(n_estimators_range, val_auc_rf, label='Test AUC')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("AUC")
plt.title("Random Forest: AUC vs. n_estimators")
plt.legend()
plt.grid(True)
plt.show()

# Accuracy plot
plt.figure(figsize=(10, 5))
plt.plot(n_estimators_range, train_acc_rf, label='Train Accuracy')
plt.plot(n_estimators_range, val_acc_rf, label='Test Accuracy')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("Accuracy")
plt.title("Random Forest: Accuracy vs. n_estimators")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 6.3. Logistic Regression: AUC vs. C and Accuracy vs C.
# ===============================
C_values = [0.01, 0.1, 1, 10, 100]
train_auc_log, val_auc_log = [], []
train_acc_log, val_acc_log = [], []

for C in C_values:
    logreg = LogisticClassifier(C=C)
    logreg.fit(clf.X_train, clf.y_train)
    train_pred = logreg.predict(clf.X_train)
    val_pred = logreg.predict(clf.X_test)

    train_auc_log.append(roc_auc_score(clf.y_train, train_pred))
    val_auc_log.append(roc_auc_score(clf.y_test, val_pred))
    train_acc_log.append(logreg.model.score(clf.X_train, clf.y_train))
    val_acc_log.append(logreg.model.score(clf.X_test, clf.y_test))

# Plot AUC
plt.figure(figsize=(10, 5))
plt.plot(C_values, train_auc_log, label='Train AUC')
plt.plot(C_values, val_auc_log, label='Test AUC')
plt.xscale('log')
plt.xlabel("Regularization Strength (C)")
plt.ylabel("AUC")
plt.title("Logistic Regression: AUC vs. C")
plt.legend()
plt.grid(True)
plt.show()

# Plot Accuracy
plt.figure(figsize=(10, 5))
plt.plot(C_values, train_acc_log, label='Train Accuracy')
plt.plot(C_values, val_acc_log, label='Test Accuracy')
plt.xscale('log')
plt.xlabel("Regularization Strength (C)")
plt.ylabel("Accuracy")
plt.title("Logistic Regression: Accuracy vs. C")
plt.legend()
plt.grid(True)
plt.show()

