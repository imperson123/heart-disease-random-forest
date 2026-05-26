# -*- coding: utf-8 -*-
"""
基于随机森林的心脏病风险预测 - 课程设计完整实验代码
数据集来源：UCI Machine Learning Repository - Heart Disease (Cleveland)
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

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
sns.set_style("whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

for d in (DATA_DIR, FIG_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

UCI_URL = (
    "http://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

TARGET_NAME = "target"


def download_dataset() -> str:
    """从 UCI 下载心脏病数据集并保存为 CSV。"""
    csv_path = os.path.join(DATA_DIR, "heart_disease.csv")
    if os.path.exists(csv_path):
        print(f"数据集已存在: {csv_path}")
        return csv_path

    print("正在从 UCI 下载数据集...")
    try:
        resp = requests.get(UCI_URL, timeout=60)
        resp.raise_for_status()
        raw_text = resp.text
    except requests.RequestException:
        import urllib.request

        raw_path = os.path.join(DATA_DIR, "heart_disease_raw.data")
        urllib.request.urlretrieve(UCI_URL, raw_path)
        with open(raw_path, encoding="utf-8") as f:
            raw_text = f.read()

    lines = [line.strip() for line in raw_text.strip().split("\n") if line.strip()]
    rows = [line.split(",") for line in lines]
    df = pd.DataFrame(rows, columns=FEATURE_NAMES + [TARGET_NAME])

    df.replace("?", np.nan, inplace=True)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_NAME] = (df[TARGET_NAME] > 0).astype(int)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"数据集已保存: {csv_path}")
    return csv_path


def plot_missing_values(data: pd.DataFrame) -> None:
    missing = data.isnull().sum()
    missing = missing[missing > 0]

    fig, ax = plt.subplots(figsize=(8, 4))
    if missing.empty:
        ax.bar(["All Features"], [0], color="#4C72B0")
        ax.set_title("Missing Value Count (No Missing After Processing)")
    else:
        missing.plot(kind="bar", ax=ax, color="#C44E52")
        ax.set_title("Missing Value Count")
    ax.set_ylabel("Missing Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "missing_values.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_data_overview(data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    counts = data[TARGET_NAME].value_counts().sort_index()
    labels = ["No Disease (0)", "Disease (1)"]
    colors = ["#55A868", "#C44E52"]
    axes[0].bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors)
    axes[0].set_title("Label Distribution")
    axes[0].set_ylabel("Sample Count")

    numeric_cols = [c for c in data.columns if c != TARGET_NAME]
    means = data[numeric_cols].mean().sort_values(ascending=False).head(8)
    axes[1].barh(means.index.astype(str), means.values, color="#4C72B0")
    axes[1].set_title("Top 8 Feature Means")
    axes[1].set_xlabel("Mean Value")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_overview.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_boxplot_outliers(data: pd.DataFrame) -> None:
    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, ax = plt.subplots(figsize=(10, 5))
    data[numeric_cols].boxplot(ax=ax)
    ax.set_title("Boxplot of Numeric Features (Outlier Detection)")
    ax.set_ylabel("Feature Value")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "boxplot_outliers.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_distribution(data: pd.DataFrame) -> None:
    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.histplot(data[col], kde=True, ax=axes[i], color="#4C72B0")
        axes[i].set_title(f"{col} Distribution")
    axes[-1].axis("off")
    plt.suptitle("Numeric Feature Distributions", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmap(data: pd.DataFrame) -> None:
    corr = data.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_scaled_distribution(X_scaled: np.ndarray, feature_names: list) -> None:
    df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
    cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.histplot(df_scaled[col], kde=True, ax=axes[i], color="#8172B3")
        axes[i].set_title(f"{col} (Scaled)")
    axes[-1].axis("off")
    plt.suptitle("Feature Distributions After Z-Score Scaling", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scaled_feature_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_curve(y_test, y_prob) -> float:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", color="#C44E52", lw=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roc_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()
    return roc_auc


def plot_feature_importance(model, feature_names) -> None:
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:10]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in idx[::-1]],
        importances[idx[::-1]],
        color="#4C72B0",
    )
    ax.set_title("Random Forest Feature Importance (Top 10)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_metrics_comparison(metrics_before: dict, metrics_after: dict) -> None:
    names = list(metrics_before.keys())
    before = [metrics_before[k] for k in names]
    after = [metrics_after[k] for k in names]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, before, width, label="Before Tuning", color="#4C72B0")
    ax.bar(x + width / 2, after, width, label="After Tuning", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance: Before vs After Hyperparameter Tuning")
    ax.legend()
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - width / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "metrics_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_algorithm_comparison(rf_metrics: dict, lr_metrics: dict) -> None:
    names = list(rf_metrics.keys())
    rf_vals = [rf_metrics[k] for k in names]
    lr_vals = [lr_metrics[k] for k in names]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, rf_vals, width, label="Random Forest", color="#4C72B0")
    ax.bar(x + width / 2, lr_vals, width, label="Logistic Regression", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Random Forest vs Logistic Regression")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "algorithm_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_decision_tree_flow() -> None:
    """绘制决策树/随机森林算法流程示意图。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (1, 4.5, "Raw Dataset"),
        (4, 4.5, "Bootstrap\nSampling"),
        (7, 4.5, "Train\nDecision Tree"),
        (4, 2.5, "Repeat n\ntimes"),
        (7, 2.5, "Majority\nVoting"),
        (4, 0.8, "Final Prediction"),
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x - 0.9, y - 0.35), 1.8, 0.7, fill=True, color="#DDEEFF", ec="#336699"))
        ax.text(x, y, text, ha="center", va="center", fontsize=10)

    arrows = [(1.9, 4.5, 3.1, 4.5), (4.9, 4.5, 6.1, 4.5), (4, 4.15, 4, 2.85), (7, 4.15, 7, 2.85), (4.9, 2.5, 6.1, 2.5), (7, 2.15, 4, 1.15)]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#333"))

    ax.set_title("Random Forest Algorithm Flowchart", fontsize=14, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "rf_algorithm_flow.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 60)
    print("基于随机森林的心脏病风险预测 - 课程设计实验")
    print("=" * 60)

    csv_path = download_dataset()
    data = pd.read_csv(csv_path)

    print("\n【1. 数据加载】")
    print(f"数据维度: {data.shape}")
    print("\n前 5 行数据:")
    print(data.head())
    print("\n数据类型:")
    print(data.dtypes)

    plot_data_overview(data)
    plot_decision_tree_flow()

    print("\n【2. 数据探索 - 缺失值统计】")
    print(data.isnull().sum())
    plot_missing_values(data)
    plot_boxplot_outliers(data)
    plot_feature_distribution(data)
    plot_correlation_heatmap(data)

    print("\n【3. 缺失值处理】使用数值型特征均值填充")
    data = data.fillna(data.mean(numeric_only=True))
    print(f"处理后缺失值总数: {data.isnull().sum().sum()}")

    X = data.drop(TARGET_NAME, axis=1)
    y = data[TARGET_NAME]
    feature_names = list(X.columns)

    print("\n【4. 特征标准化】Z-Score StandardScaler")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    plot_scaled_distribution(X_scaled, feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n【5. 数据集划分】训练集: {X_train.shape[0]}, 测试集: {X_test.shape[0]}")

    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n【6. 模型评估 - 调参前】")
    print(f"准确率 Accuracy: {accuracy:.4f}")
    print(f"精确率 Precision: {precision:.4f}")
    print(f"召回率 Recall: {recall:.4f}")
    print(f"F1 值: {f1:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=["无心脏病", "有心脏病"]))

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm)
    roc_auc = plot_roc_curve(y_test, y_prob)
    plot_feature_importance(model, feature_names)

    metrics_before = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }

    print("\n【7. 超参数调优 GridSearchCV】")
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
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    print("最优参数:", grid_search.best_params_)

    best_model = grid_search.best_estimator_
    best_pred = best_model.predict(X_test)
    acc2 = accuracy_score(y_test, best_pred)
    prec2 = precision_score(y_test, best_pred)
    rec2 = recall_score(y_test, best_pred)
    f1_2 = f1_score(y_test, best_pred)

    print("\n【8. 调参后评估】")
    print(f"准确率: {acc2:.4f}, 精确率: {prec2:.4f}, 召回率: {rec2:.4f}, F1: {f1_2:.4f}")

    metrics_after = {
        "Accuracy": acc2,
        "Precision": prec2,
        "Recall": rec2,
        "F1": f1_2,
    }
    plot_metrics_comparison(metrics_before, metrics_after)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_metrics = {
        "Accuracy": accuracy_score(y_test, lr_pred),
        "Precision": precision_score(y_test, lr_pred),
        "Recall": recall_score(y_test, lr_pred),
        "F1": f1_score(y_test, lr_pred),
    }
    print("\n【9. 对比实验 - 逻辑回归】", lr_metrics)
    plot_algorithm_comparison(metrics_before, lr_metrics)

    pd.DataFrame(
        [
            {"指标": "Accuracy", "调参前": metrics_before["Accuracy"], "调参后": metrics_after["Accuracy"], "逻辑回归": lr_metrics["Accuracy"]},
            {"指标": "Precision", "调参前": metrics_before["Precision"], "调参后": metrics_after["Precision"], "逻辑回归": lr_metrics["Precision"]},
            {"指标": "Recall", "调参前": metrics_before["Recall"], "调参后": metrics_after["Recall"], "逻辑回归": lr_metrics["Recall"]},
            {"指标": "F1", "调参前": metrics_before["F1"], "调参后": metrics_after["F1"], "逻辑回归": lr_metrics["F1"]},
        ]
    ).to_csv(os.path.join(OUTPUT_DIR, "experiment_results.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(OUTPUT_DIR, "results_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"样本数: {len(data)}\n")
        f.write(f"特征数: {len(feature_names)}\n")
        f.write(f"调参前 Accuracy: {accuracy:.4f}\n")
        f.write(f"调参后 Accuracy: {acc2:.4f}\n")
        f.write(f"最优参数: {grid_search.best_params_}\n")
        f.write(f"AUC: {roc_auc:.4f}\n")
        f.write(f"逻辑回归 Accuracy: {lr_metrics['Accuracy']:.4f}\n")

    print("\n" + "=" * 60)
    print(f"图片已保存至: {FIG_DIR}")
    print(f"结果已保存至: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
