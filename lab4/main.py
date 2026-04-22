import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
)
df = pd.read_csv("clean_dataset.csv")

q33 = df["total"].quantile(0.33)
q66 = df["total"].quantile(0.66)

def classify_flow(val):
    if val <= q33:
        return 0
    elif val <= q66:
        return 1
    else:
        return 2

df["target"] = df["total"].apply(classify_flow)

region_cols = ["asia", "africa", "europe", "oceania"]
top_countries = (
    df.drop(columns=["year", "total", "target"] + region_cols)
    .sum()
    .nlargest(10)
    .index.tolist()
)
feature_cols = region_cols + top_countries

X = df[feature_cols].fillna(0)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Датасет: {df.shape[0]} строк, признаков: {len(feature_cols)}")
print(f"Классы: 0=низкий (≤{q33:.0f}), 1=средний, 2=высокий (>{q66:.0f})")
print(f"Обучение: {X_train.shape[0]}, тест: {X_test.shape[0]}\n")
print("Распределение классов:\n", df["target"].value_counts().sort_index(), "\n")

rf = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    oob_score=True,
    random_state=42,
)
rf.fit(X_train, y_train)

oob_error = 1 - rf.oob_score_
rf_pred   = rf.predict(X_test)
rf_acc    = accuracy_score(y_test, rf_pred)
rf_proba  = rf.predict_proba(X_test)

print("=" * 50)
print("Случайный лес")
print(f"  OOB Accuracy : {rf.oob_score_:.4f}")
print(f"  OOB Error    : {oob_error:.4f}")
print(f"  Test Accuracy: {rf_acc:.4f}")
print()
print(classification_report(y_test, rf_pred,
      target_names=["низкий", "средний", "высокий"]))

ada = AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42)
ada.fit(X_train, y_train)

ada_pred  = ada.predict(X_test)
ada_acc   = accuracy_score(y_test, ada_pred)
ada_proba = ada.predict_proba(X_test)

print("=" * 50)
print("AdaBoost")
print(f"  Test Accuracy: {ada_acc:.4f}")
print()
print(classification_report(y_test, ada_pred,
      target_names=["низкий", "средний", "высокий"]))

gb = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
)
gb.fit(X_train, y_train)

gb_pred  = gb.predict(X_test)
gb_acc   = accuracy_score(y_test, gb_pred)
gb_proba = gb.predict_proba(X_test)

print("=" * 50)
print("Градиентный бустинг")
print(f"  Test Accuracy: {gb_acc:.4f}")
print()
print(classification_report(y_test, gb_pred,
      target_names=["низкий", "средний", "высокий"]))

classes = [0, 1, 2]
class_names = ["низкий", "средний", "высокий"]
colors = ["#e74c3c", "#3498db", "#2ecc71"]
y_test_bin = label_binarize(y_test, classes=classes)

fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor("#f8f9fa")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

model_info = [
    ("Случайный лес",       rf_proba,  "#e74c3c"),
    ("AdaBoost",            ada_proba, "#3498db"),
    ("Градиентный бустинг", gb_proba,  "#2ecc71"),
]

for col, (title, proba, clr) in enumerate(model_info):
    ax = fig.add_subplot(gs[0, col])
    ax.set_facecolor("#ffffff")
    for i, (cname, c) in enumerate(zip(class_names, ["#e74c3c", "#3498db", "#2ecc71"])):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{cname} (AUC={roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel("FPR", fontsize=10)
    ax.set_ylabel("TPR", fontsize=10)
    ax.set_title(f"ROC — {title}", fontsize=12, fontweight="bold", pad=8)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)

for col, (title, pred) in enumerate([
    ("Случайный лес", rf_pred),
    ("AdaBoost", ada_pred),
    ("Градиентный бустинг", gb_pred),
]):
    ax = fig.add_subplot(gs[1, col])
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, pred,
        display_labels=class_names,
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Матрица ошибок — {title}", fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(axis="x", rotation=15)
ax0 = fig.add_subplot(gs[2, 0])
ax0.set_facecolor("#ffffff")
names = ["Случайный\nлес", "AdaBoost", "Градиентный\nбустинг"]
accs  = [rf_acc, ada_acc, gb_acc]
bars  = ax0.bar(names, accs, color=["#e74c3c","#3498db","#2ecc71"],
                edgecolor="white", width=0.5)
for bar, val in zip(bars, accs):
    ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax0.set_ylim(0, 1.1)
ax0.set_ylabel("Accuracy", fontsize=11)
ax0.set_title("Сравнение точности (тест)", fontsize=12, fontweight="bold", pad=8)
ax0.grid(axis="y", alpha=0.3)

ax1 = fig.add_subplot(gs[2, 1])
ax1.set_facecolor("#ffffff")
oob_errors = []
n_range = range(10, 201, 10)
for n in n_range:
    m = RandomForestClassifier(n_estimators=n, max_features="sqrt",
                               oob_score=True, random_state=42)
    m.fit(X_train, y_train)
    oob_errors.append(1 - m.oob_score_)
ax1.plot(list(n_range), oob_errors, color="#e74c3c", lw=2.5, marker="o", markersize=4)
ax1.set_xlabel("Число деревьев", fontsize=11)
ax1.set_ylabel("OOB Error", fontsize=11)
ax1.set_title("OOB Error vs число деревьев (RF)", fontsize=12, fontweight="bold", pad=8)
ax1.grid(alpha=0.3)
ax2 = fig.add_subplot(gs[2, 2])
ax2.set_facecolor("#ffffff")
importances = rf.feature_importances_
idx = np.argsort(importances)[::-1][:10]
ax2.barh(
    [feature_cols[i] for i in idx][::-1],
    importances[idx][::-1],
    color="#e74c3c", edgecolor="white"
)
ax2.set_xlabel("Важность признака", fontsize=11)
ax2.set_title("Топ-10 важных признаков (RF)", fontsize=12, fontweight="bold", pad=8)
ax2.grid(axis="x", alpha=0.3)


plt.tight_layout()
plt.show()