# 基于随机森林的心脏病风险预测 — 课程设计

## 选题
**基于随机森林的心脏病风险预测**（UCI Heart Disease Cleveland 数据集）

## 目录结构
```
heart_disease_course/
├── main.py              # 完整实验代码（下载数据、预处理、建模、出图）
├── report_code.py       # 报告用精简代码（便于粘贴）
├── report.tex           # LaTeX 课程设计报告源文件
├── report.pdf           # 已编译 PDF 报告（15 页）
├── presentation.tex     # Beamer 答辩 PPT 源文件
├── presentation.pdf     # 已编译答辩幻灯片（16 页）
├── requirements.txt     # Python 依赖
├── data/
│   └── heart_disease.csv
├── figures/             # 12 张实验图表
└── output/
    ├── experiment_results.csv
    └── results_summary.txt
```

## 快速运行

```powershell
cd d:\wangjiaxuan\heart_disease_course
pip install -r requirements.txt
python main.py
```

## 重新编译 PDF

```powershell
cd d:\wangjiaxuan\heart_disease_course
xelatex report.tex
xelatex report.tex
```

## 重新编译答辩 PPT（Beamer PDF）

```powershell
cd d:\wangjiaxuan\heart_disease_course
xelatex presentation.tex
xelatex presentation.tex
```

## 实验结果摘要

| 指标 | 调参前 | 调参后 |
|------|--------|--------|
| Accuracy | 0.8525 | **0.8852** |
| Precision | 0.7879 | **0.8387** |
| Recall | 0.9286 | 0.9286 |
| F1 | 0.8525 | **0.8814** |
| AUC | 0.9383 | — |

最优超参数：`n_estimators=150`, `max_depth=3`, `min_samples_split=5`

## 生成的图片（figures/）
1. data_overview.png — 标签分布与特征均值
2. missing_values.png — 缺失值统计
3. boxplot_outliers.png — 箱型图异常值检测
4. feature_distribution.png — 特征分布
5. correlation_heatmap.png — 相关性热力图
6. scaled_feature_distribution.png — 标准化后分布
7. rf_algorithm_flow.png — 随机森林流程图
8. confusion_matrix.png — 混淆矩阵
9. roc_curve.png — ROC 曲线
10. feature_importance.png — 特征重要性
11. metrics_comparison.png — 调参前后对比
12. algorithm_comparison.png — 随机森林 vs 逻辑回归

## 提交前请修改
- `report.tex` 封面中的 **姓名、学号、学院、专业**
- 如需 Word 版本，可将 PDF 转为 Word 或复制 LaTeX 内容
