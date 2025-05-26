from util.img_util import ImageDataLoader
from util.classifier import LogisticClassifier, RandomForestClassifierWrapper, KNNClassifier, FeatureBasedCancerClassifier
from util.resize_images import ImageResizer
from util.inpaint_util import HAIR
import pandas as pd
import numpy as np
import sys, os
from PIL import Image
from util.get_compactness import get_compactness
from util.get_multicolor_rate import get_multicolor_rate
from util.mean_assimetry import mean_asymmetry
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


#insert your input folder
input_folder=r"D:\egyetem\projects_in_ds\2025-FYP-groupX-ray-Tetra\testdata"

loader = ImageDataLoader(input_folder)
resizer = ImageResizer(target_size=(224, 224))  
results=[]

for filename, rgb_img, _ in loader:
    try:
        rgb_img_pil = Image.fromarray(rgb_img)   
        resized = resizer.resize_png(rgb_img_pil)      
        hairless=HAIR.hair_extraction(resized)
    
        compact=get_compactness(hairless)
        assymetry=mean_asymmetry(hairless)
        print('yippe?')
        multicolor=get_multicolor_rate(hairless)
        
        results.append({
            "IMG_ID" : filename,
            "Compactness" :compact,
            "Mean_Assymetry" : assymetry,
            "Multicolor_rate" : multicolor
        })
    except Exception as e:
        print(f"Error processing {filename}: {e}")

df=pd.DataFrame(results)

#==========================================

# Load and filter features
baseline_features = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate','Diagnostic']
df = df[baseline_features]

# Feature selection
feature_cols = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate','Diagnostic']
clf = FeatureBasedCancerClassifier(
    df,
    feature_cols=['Compactness', 'Mean_Assymetry', 'Multicolor_rate','Diagnostic'],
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
# 5. ROC Curve for KNN
# ===============================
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

# ===============================
# 6. KNN Tuning: AUC vs. k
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

plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_auc, label='Train AUC')
plt.plot(range(1, 16), val_auc, label='Test AUC')
plt.xlabel("k")
plt.ylabel("AUC")
plt.title("AUC vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 7. KNN Tuning: Accuracy vs. k
# ===============================
plt.figure(figsize=(10, 5))
plt.plot(range(1, 16), train_acc, label='Train Accuracy')
plt.plot(range(1, 16), val_acc, label='Test Accuracy')
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("Accuracy vs. Number of Neighbors")
plt.legend()
plt.grid(True)
plt.show()


      