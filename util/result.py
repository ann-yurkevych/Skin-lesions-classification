import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from util.classifier import FeatureBasedCancerClassifier, LogisticClassifier, RandomForestClassifierWrapper
from util.classifier import KNNClassifier
from sklearn.metrics import roc_curve, auc
"""
All this file should be transformed to  main class for result
"""
df = pd.read_excel("data_exploration/hairless.xlsx")  # Make sure path is correct
baseline_features = ['compactness', 'Assymetry', 'Multicolor_rate', 'diagnostic']
# extended_features = ['compactness', 'Assymetry', 'Multicolor_rate', 'Pigment_network', 'Irregular_pigmentation', 'diagnostic']
df = df[['compactness', 'Assymetry', 'Multicolor_rate', 'diagnostic']] # replace with baseline and extended 

# Define your features and create the classifier

feature_cols = ['compactness', 'Assymetry', 'Multicolor_rate']
df = df[feature_cols + ['diagnostic']]

clf = FeatureBasedCancerClassifier(df, feature_cols=feature_cols, diagnostic_col='diagnostic', cancer_labels=['MEL', 'BCC', 'SCC'], test_size = 0)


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

# Step 1: Add this at the top with your other imports
from util.classifier import KNNClassifier
from sklearn.metrics import roc_curve, auc

# Step 2: Right after Random Forest evaluation, insert this block

# Evaluate KNN
knn_results = clf.evaluate_model(KNNClassifier, model_name="KNN", n_neighbors=5)

print("\nKNN confusion matrix:")
print(knn_results['conf_matrix'])

# Step 3: Append KNN to results dictionary
results['KNN'] = knn_results

# Step 4: Plot KNN ROC curve (add to your ROC plot section or separately)
y_true = clf.y_test

fpr_knn, tpr_knn, _ = roc_curve(y_true, knn_results['y_prob'])
roc_auc_knn = auc(fpr_knn, tpr_knn)

plt.figure(figsize=(8, 6))
plt.plot(fpr_knn, tpr_knn, lw=2, label=f'KNN (AUC = {roc_auc_knn:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for KNN')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 5: Plot KNN confusion matrix heatmap
sns.heatmap(knn_results['conf_matrix'], annot=True, fmt='d', cmap='Oranges')
plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Step 6: AUC vs k and Accuracy vs k tuning plot (can go at the end of your script)
train_auc = []
val_auc = []
train_acc = []
val_acc = []

for k in range(1, 16):
    knn = KNNClassifier(n_neighbors=k)
    knn.fit(clf.X_train, clf.y_train)
    train_pred = knn.predict(clf.X_train)
    val_pred = knn.predict(clf.X_test)
    train_auc.append(roc_auc_score(clf.y_train, train_pred))
    val_auc.append(roc_auc_score(clf.y_test, val_pred))
    train_acc.append(knn.model.score(clf.X_train, clf.y_train))
    val_acc.append(knn.model.score(clf.X_test, clf.y_test))

plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_auc, label='Train AUC')
plt.plot(range(1, 16), val_auc, label='Test AUC')
plt.xlabel("k")
plt.ylabel("AUC")
plt.title("AUC vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_acc, label='Train Accuracy')
plt.plot(range(1, 16), val_acc, label='Test Accuracy')
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("Accuracy vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()
