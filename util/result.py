import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from util.classifier import FeatureBasedCancerClassifier, LogisticClassifier, RandomForestClassifierWrapper

"""
All this file should be transformed to  main class for result
"""
df = pd.read_excel(r"C:\Users\Hanna's PC\OneDrive\Desktop\2025-FYP-groupC2\data_exploration\metadata_abc_extracted.xlsx")  # Make sure path is correct
baseline_features = ['compactness', 'Assymetry', 'Multicolor_rate', 'diagnostic']
# extended_features = ['compactness', 'Assymetry', 'Multicolor_rate', 'Pigment_network', 'Irregular_pigmentation', 'diagnostic']
df = df[['compactness', 'Assymetry', 'Multicolor_rate', 'diagnostic']] # replace with baseline and extended 

# Define your features and create the classifier

feature_cols = ['compactness', 'Assymetry', 'Multicolor_rate']
df = df[feature_cols + ['diagnostic']]

clf = FeatureBasedCancerClassifier(df, feature_cols=feature_cols, diagnostic_col='diagnostic', cancer_labels=['MEL', 'BCC', 'SCC'])


# Evaluate Logistic Regression
log_results = clf.evaluate_model(LogisticClassifier, model_name="Logistic Regression", threshold=0.5)

# Evaluate Random Forest
rf_results = clf.evaluate_model(RandomForestClassifierWrapper, model_name="Random Forest", n_estimators=100, max_depth=None)

print("\nLogistic Regression confusion matrix:")
print(log_results['conf_matrix'])

print("\nRandom Forest confusion matrix:")
print(rf_results['conf_matrix'])


"""
    f1_score: 0.40443213296398894
roc_auc: 0.5040185002653726
mcc: 0.04919965341069002
specificity: 0.7107438016528925
conf_matrix: [[172  70]
 [145  73]]
log_loss: 0.6950846563600753
brier_score: 0.2509636239841701

Random Forest Metrics:
accuracy: 0.532608695652174
balanced_accuracy: 0.5332663583289105
precision: 0.5063829787234042
recall: 0.5458715596330275
f1_score: 0.5253863134657837
roc_auc: 0.5638505572825839
mcc: 0.06645780551828663
specificity: 0.5206611570247934
conf_matrix: [[126 116]
 [ 99 119]]
log_loss: 0.7013862328203445
brier_score: 0.2534666793478261

Logistic Regression confusion matrix:
[[172  70]
 [145  73]]

Random Forest confusion matrix:
[[126 116]
 [ 99 119]]
    """

results = {
    'Logistic Regression': log_results,
    'Random Forest': rf_results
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


cm_log = log_results['conf_matrix']
cm_rf = rf_results['conf_matrix']


fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Heatmap for Logistic Regression
sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues', ax=axs[0])
axs[0].set_title('Logistic Regression Confusion Matrix')
axs[0].set_xlabel('Predicted Label')
axs[0].set_ylabel('True Label')

# Heatmap for Random Forest
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axs[1])
axs[1].set_title('Random Forest Confusion Matrix')
axs[1].set_xlabel('Predicted Label')
axs[1].set_ylabel('True Label')

plt.tight_layout()
plt.show()