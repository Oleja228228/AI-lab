import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.metrics import mean_squared_error, r2_score, roc_curve, auc

df = pd.read_csv('clean_dataset.csv')
df = df.copy()

# ========== РЕГРЕССИЯ ==========
X = df[['year', 'asia', 'europe', 'africa', 'north_america', 'south_america', 'oceania']].fillna(0)
y = df['total']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model_reg = DecisionTreeRegressor(max_depth=5, random_state=42)
model_reg.fit(X_train, y_train)

y_pred = model_reg.predict(X_test)

print("РЕГРЕССИЯ:")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R2: {r2_score(y_test, y_pred):.4f}")
print(f"Глубина: {model_reg.get_depth()}")

# ========== КЛАССИФИКАЦИЯ ==========
target = (df['total'] > df['total'].median()).astype(int)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, target, test_size=0.3, random_state=42, stratify=target)

model_clf = DecisionTreeClassifier(max_depth=5, random_state=42)
model_clf.fit(X_train_c, y_train_c)

y_proba = model_clf.predict_proba(X_test_c)[:, 1]

fpr, tpr, _ = roc_curve(y_test_c, y_proba)
roc_auc = auc(fpr, tpr)

print("\nКЛАССИФИКАЦИЯ:")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Accuracy: {model_clf.score(X_test_c, y_test_c):.4f}")

# ========== ROC-кривая ==========
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC-curve')
plt.legend()
plt.show()

# ========== Дерево регрессии ==========
plt.figure(figsize=(20, 10))
plot_tree(model_reg, feature_names=X.columns, filled=True, max_depth=3)
plt.title('Decision Tree Regressor')
plt.show()