"""
Home Credit Default Risk - 结果分析
分析模型性能、特征重要性并生成可视化图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体(可选)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
sns.set_style("whitegrid")
sns.set_palette("husl")

print("=" * 70)
print("HOME CREDIT DEFAULT RISK - 结果分析")
print("=" * 70)

# ==================== 1. 加载数据 ====================
print("\n1. 加载数据...")
print("-" * 70)

# 加载排行榜
leaderboard = pd.read_csv('model_leaderboard.csv')
print(f"✓ 模型排行榜加载完成: {len(leaderboard)} 个模型")

# 加载特征重要性
try:
    feature_importance = pd.read_csv('feature_importance.csv', index_col=0)
    # 将索引转为列
    feature_importance = feature_importance.reset_index()
    feature_importance.columns = ['feature', 'importance', 'stddev', 'p_value', 'n', 'p99_high', 'p99_low']
    # 按重要性排序
    feature_importance = feature_importance.sort_values('importance', ascending=False).reset_index(drop=True)
    print(f"✓ 特征重要性加载完成: {len(feature_importance)} 个特征")
except Exception as e:
    feature_importance = None
    print(f"⚠ 特征重要性文件加载失败: {e}")

# 加载提交文件
submission = pd.read_csv('submission.csv')
print(f"✓ 提交文件加载完成: {len(submission)} 个预测")

# ==================== 2. 模型性能分析 ====================
print("\n" + "=" * 70)
print("2. 模型性能分析")
print("=" * 70)

# Top 10 模型
top_models = leaderboard.head(10).copy()

print("\n最佳 10 个模型:")
print(top_models[['model', 'score_val', 'pred_time_val', 'fit_time']].to_string(index=False))

# 统计信息
print(f"\n性能统计:")
print(f"  最高分: {leaderboard['score_val'].max():.6f}")
print(f"  平均分: {leaderboard['score_val'].mean():.6f}")
print(f"  最低分: {leaderboard['score_val'].min():.6f}")
print(f"  标准差: {leaderboard['score_val'].std():.6f}")

# 可视化 - 模型性能对比
plt.figure(figsize=(14, 8))

# 子图1: Top 10 模型分数
plt.subplot(2, 2, 1)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_models)))
bars = plt.barh(range(len(top_models)), top_models['score_val'], color=colors)
plt.yticks(range(len(top_models)), top_models['model'])
plt.xlabel('Validation ROC-AUC Score', fontsize=10)
plt.title('Top 10 Models Performance', fontsize=12, fontweight='bold')
plt.gca().invert_yaxis()

# 在柱状图上添加数值
for i, (idx, row) in enumerate(top_models.iterrows()):
    plt.text(row['score_val'], i, f" {row['score_val']:.5f}",
             va='center', fontsize=8)

# 子图2: 训练时间 vs 性能
plt.subplot(2, 2, 2)
scatter = plt.scatter(leaderboard['fit_time'], leaderboard['score_val'],
                      s=100, alpha=0.6, c=range(len(leaderboard)), cmap='coolwarm')
plt.xlabel('Training Time (seconds)', fontsize=10)
plt.ylabel('Validation ROC-AUC', fontsize=10)
plt.title('Training Time vs Performance', fontsize=12, fontweight='bold')
plt.colorbar(scatter, label='Model Rank')

# 标注最佳模型
best_idx = leaderboard['score_val'].idxmax()
plt.scatter(leaderboard.loc[best_idx, 'fit_time'],
            leaderboard.loc[best_idx, 'score_val'],
            s=300, marker='*', c='red', edgecolors='black', linewidth=2,
            label='Best Model', zorder=5)
plt.legend()

# 子图3: 预测时间对比
plt.subplot(2, 2, 3)
top_models_sorted = top_models.sort_values('pred_time_val')
plt.barh(range(len(top_models_sorted)), top_models_sorted['pred_time_val'],
         color='steelblue', alpha=0.7)
plt.yticks(range(len(top_models_sorted)), top_models_sorted['model'])
plt.xlabel('Prediction Time (seconds)', fontsize=10)
plt.title('Top 10 Models - Prediction Speed', fontsize=12, fontweight='bold')
plt.gca().invert_yaxis()

# 子图4: 分数分布
plt.subplot(2, 2, 4)
plt.hist(leaderboard['score_val'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(leaderboard['score_val'].max(), color='red', linestyle='--',
            linewidth=2, label=f'Best: {leaderboard["score_val"].max():.5f}')
plt.axvline(leaderboard['score_val'].mean(), color='green', linestyle='--',
            linewidth=2, label=f'Mean: {leaderboard["score_val"].mean():.5f}')
plt.xlabel('Validation ROC-AUC Score', fontsize=10)
plt.ylabel('Number of Models', fontsize=10)
plt.title('Score Distribution Across All Models', fontsize=12, fontweight='bold')
plt.legend()

plt.tight_layout()
plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ 模型性能分析图已保存: model_performance_analysis.png")

# ==================== 3. 特征重要性分析 ====================
if feature_importance is not None:
    print("\n" + "=" * 70)
    print("3. 特征重要性分析")
    print("=" * 70)

    # 统计
    print(f"\n特征统计:")
    print(f"  总特征数: {len(feature_importance)}")
    print(f"  非零重要性: {(feature_importance['importance'] > 0).sum()}")
    print(f"  零重要性: {(feature_importance['importance'] == 0).sum()}")

    # Top 50 特征
    top_features = feature_importance.head(50)

    print(f"\nTop 20 最重要特征:")
    for i, (idx, row) in enumerate(feature_importance.head(20).iterrows(), 1):
        print(f"  {i:2d}. {row['feature']:45s} {row['importance']:10.4f}")

    # 可视化特征重要性
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 子图1: Top 30 特征重要性
    ax1 = axes[0, 0]
    top30 = feature_importance.head(30)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top30)))
    ax1.barh(range(len(top30)), top30['importance'], color=colors)
    ax1.set_yticks(range(len(top30)))
    ax1.set_yticklabels(top30['feature'], fontsize=8)
    ax1.set_xlabel('Importance Score', fontsize=10)
    ax1.set_title('Top 30 Feature Importance', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()

    # 子图2: 累积重要性
    ax2 = axes[0, 1]
    cumsum = feature_importance['importance'].cumsum()
    cumsum_pct = cumsum / cumsum.max() * 100
    ax2.plot(range(len(cumsum_pct)), cumsum_pct, linewidth=2, color='steelblue')
    ax2.axhline(y=80, color='red', linestyle='--', label='80% threshold')
    ax2.axhline(y=90, color='orange', linestyle='--', label='90% threshold')
    ax2.axhline(y=95, color='green', linestyle='--', label='95% threshold')
    ax2.set_xlabel('Number of Features', fontsize=10)
    ax2.set_ylabel('Cumulative Importance (%)', fontsize=10)
    ax2.set_title('Cumulative Feature Importance', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 找到达到各阈值需要的特征数
    n_80 = (cumsum_pct >= 80).argmax()
    n_90 = (cumsum_pct >= 90).argmax()
    n_95 = (cumsum_pct >= 95).argmax()
    print(f"\n达到重要性阈值所需特征数:")
    print(f"  80% 重要性: 前 {n_80 +1} 个特征")
    print(f"  90% 重要性: 前 {n_90 +1} 个特征")
    print(f"  95% 重要性: 前 {n_95 +1} 个特征")