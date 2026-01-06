import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("winequality-red.csv", sep=';')

# 1. Compute mean alcohol for each quality score
mean_alcohol_by_quality = df.groupby('quality')['alcohol'].mean().sort_index()

# 2. Print exact data values for clarity before plotting
print("Mean alcohol by quality:")
for quality, mean_alc in mean_alcohol_by_quality.items():
    print(f"  Quality {quality}: {mean_alc:.2f}% ABV")

# 3. Create a bar chart
plt.figure(figsize=(8, 5))
sns.barplot(x=mean_alcohol_by_quality.index, 
            y=mean_alcohol_by_quality.values, 
            palette='viridis')
plt.title('Mean Alcohol Content by Wine Quality')
plt.xlabel('Quality Score')
plt.ylabel('Mean Alcohol (% ABV)')
plt.tight_layout()
plt.show()

# 4. Identify which quality has the highest mean alcohol
best_quality = mean_alcohol_by_quality.idxmax()
best_value = mean_alcohol_by_quality.max()
print(f"\nQuality score with highest mean alcohol: {best_quality} ({best_value:.2f}% ABV)")

# 5. Compare mean volatile acidity for low vs. high quality
low_quality_va = df[df['quality'] <= 5]['volatile acidity'].mean()
high_quality_va = df[df['quality'] >= 7]['volatile acidity'].mean()
print("\nMean volatile acidity:")
print(f"  Low quality (<=5): {low_quality_va:.3f}")
print(f"  High quality (>=7): {high_quality_va:.3f}")

# 6. Create a new binary feature 'high_quality'
df['high_quality'] = (df['quality'] >= 7).astype(int)
print(f"\nNew feature 'high_quality' added. Value counts:\n{df['high_quality'].value_counts()}")

# 7. Prepare data and train a Random Forest classifier
features = df.drop(columns=['quality', 'high_quality'])
target = df['high_quality']
X_train, X_test, y_train, y_test = train_test_split(features, target,
                                                    test_size=0.2,
                                                    random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 8. Evaluate model performance
accuracy = model.score(X_test, y_test)
print(f"\nModel accuracy on test set: {accuracy:.3f}")

# 9. Detailed metrics: classification report and confusion matrix
y_pred = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Quality','High Quality']))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pred Low','Pred High'],
            yticklabels=['True Low','True High'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# 10. ROC curve and AUC
y_proba = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC: {roc_auc:.3f}")

# print exact ROC values before plotting
print("\nROC Curve Data Points:")
for x, y in zip(fpr, tpr):
    print(f"  FPR: {x:.3f}, TPR: {y:.3f}")

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
plt.plot([0,1], [0,1], 'k--', label='Chance')
plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# 11. Feature importances
importances = model.feature_importances_
feature_names = features.columns
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("\nFeature Importances:")
for feat, imp in feat_imp.items():
    print(f"  {feat}: {imp:.4f}")

plt.figure(figsize=(8, 6))
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='magma')
plt.title('Feature Importances from Random Forest')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()