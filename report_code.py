# -*- coding: utf-8 -*-
"""
课程设计报告用完整代码（与 main.py 一致，便于粘贴到 Word/LaTeX）
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ===================== 1. 数据加载 =====================
DATA_PATH = "data/heart_disease.csv"
data = pd.read_csv(DATA_PATH)

print("数据维度:", data.shape)
print("前 5 行数据:")
print(data.head())
print("数据类型:")
print(data.dtypes)

# ===================== 2. 数据探索 =====================
print("缺失值统计：")
print(data.isnull().sum())

# ===================== 3. 缺失值处理 =====================
# 对数值型特征使用均值填充（ca、thal 存在少量缺失）
data = data.fillna(data.mean(numeric_only=True))

# ===================== 4. 划分特征和标签 =====================
X = data.drop("target", axis=1)
y = data["target"]

# ===================== 5. 特征标准化（Z-Score） =====================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===================== 6. 划分训练集和测试集（8:2） =====================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ===================== 7. 构建随机森林模型 =====================
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
)

# ===================== 8. 模型训练 =====================
model.fit(X_train, y_train)

# ===================== 9. 模型预测 =====================
y_pred = model.predict(X_test)

# ===================== 10. 模型评估 =====================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("模型评估结果：")
print("准确率 Accuracy:", accuracy)
print("精确率 Precision:", precision)
print("召回率 Recall:", recall)
print("F1值:", f1)
print("分类报告：")
print(classification_report(y_test, y_pred))

# ===================== 11. 混淆矩阵 =====================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.savefig("figures/confusion_matrix.png", dpi=300)
plt.close()

# ===================== 12. ROC 曲线 =====================
y_prob = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label="AUC = %.3f" % roc_auc)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("figures/roc_curve.png", dpi=300)
plt.close()

# ===================== 13. 超参数调优 =====================
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, 7, None],
    "min_samples_split": [2, 5, 10],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
)

grid_search.fit(X_train, y_train)
print("最优参数：")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_
best_pred = best_model.predict(X_test)

print("调参后准确率：", accuracy_score(y_test, best_pred))
print("调参后精确率：", precision_score(y_test, best_pred))
print("调参后召回率：", recall_score(y_test, best_pred))
print("调参后F1值：", f1_score(y_test, best_pred))

# ===================== 14. 对比实验：逻辑回归 =====================
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print("逻辑回归准确率：", accuracy_score(y_test, lr_pred))
