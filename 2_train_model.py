"""
Home Credit Default Risk - 模型训练
使用 AutoGluon 训练模型并生成预测
"""

import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("HOME CREDIT DEFAULT RISK - 模型训练")
print("=" * 70)

# ==================== 1. 加载特征 ====================
print("\n1. 加载特征数据...")
print("-" * 70)

train = pd.read_csv('train_features.csv')
test = pd.read_csv('test_features.csv')

print(f"训练集形状: {train.shape}")
print(f"测试集形状: {test.shape}")
print(f"\n目标变量分布:")
print(train['TARGET'].value_counts(normalize=True))

# 准备训练数据
train_data = train.drop(['SK_ID_CURR'], axis=1)
test_data = test.drop(['SK_ID_CURR'], axis=1)
test_ids = test['SK_ID_CURR'].copy()

print(f"\n特征数量: {train_data.shape[1] - 1}")
print(f"训练样本数: {train_data.shape[0]}")
print(f"测试样本数: {test_data.shape[0]}")

# ==================== 2. AutoGluon 配置 ====================
print("\n" + "=" * 70)
print("2. 配置 AutoGluon")
print("-" * 70)

# 设置训练参数
TIME_LIMIT = 3600  # 训练时间限制(秒) - 1小时
# PRESET = 'best_quality'  # 可选: 'medium_quality', 'good_quality', 'best_quality'
PRESET = 'medium_quality'  # 可选: 'medium_quality', 'good_quality', 'best_quality'

print(f"训练配置:")
print(f"  时间限制: {TIME_LIMIT} 秒 ({TIME_LIMIT/60:.1f} 分钟)")
print(f"  预设质量: {PRESET}")
print(f"  评估指标: ROC-AUC")

# ==================== 3. 创建预测器 ====================
print("\n" + "=" * 70)
print("3. 创建 AutoGluon 预测器")
print("-" * 70)

predictor = TabularPredictor(
    label='TARGET',
    eval_metric='roc_auc',
    path='./autogluon_models',
    problem_type='binary',
    verbosity=2
)

print("✓ 预测器创建成功")

# ==================== 4. 训练模型 ====================
print("\n" + "=" * 70)
print("4. 开始训练模型")
print("=" * 70)
print("\n这可能需要一些时间，请耐心等待...\n")

predictor.fit(
    train_data,
    time_limit=TIME_LIMIT,
    presets=PRESET,
    hyperparameters={
        'GBM': [
            {'extra_trees': True, 'ag_args': {'name_suffix': 'XT'}},
            {},
        ],
        'CAT': {},
        'RF': [
            {'criterion': 'gini', 'ag_args': {'name_suffix': 'Gini', 'problem_types': ['binary']}},
            {'criterion': 'entropy', 'ag_args': {'name_suffix': 'Entr', 'problem_types': ['binary']}},
        ],
        'NN_TORCH': {},
    },
    excluded_model_types=['KNN', 'FASTAI'],  # 排除较慢的模型
)

print("\n" + "=" * 70)
print("✓ 模型训练完成!")
print("=" * 70)

# ==================== 5. 获取模型排行榜 ====================
print("\n" + "=" * 70)
print("5. 模型性能排行榜")
print("=" * 70)

leaderboard = predictor.leaderboard(train_data, silent=True)
print("\n" + leaderboard.to_string())

# 保存排行榜
leaderboard.to_csv('model_leaderboard.csv', index=False)
print(f"\n✓ 排行榜已保存到: model_leaderboard.csv")

# 最佳模型信息
best_model = leaderboard.iloc[0]['model']
best_score = leaderboard.iloc[0]['score_val']
best_pred_time = leaderboard.iloc[0]['pred_time_val']
best_fit_time = leaderboard.iloc[0]['fit_time']

print("\n" + "=" * 70)
print("最佳模型信息")
print("=" * 70)
print(f"模型名称: {best_model}")
print(f"验证 ROC-AUC: {best_score:.6f}")
print(f"训练时间: {best_fit_time:.2f} 秒")
print(f"预测时间: {best_pred_time:.4f} 秒")

# ==================== 6. 特征重要性 ====================
print("\n" + "=" * 70)
print("6. 计算特征重要性")
print("=" * 70)

try:
    feature_importance = predictor.feature_importance(train_data)

    print("\nTop 30 最重要特征:")
    print(feature_importance.head(30).to_string())

    # 保存特征重要性
    feature_importance.to_csv('feature_importance.csv')
    print(f"\n✓ 特征重要性已保存到: feature_importance.csv")

    # 显示特征重要性统计
    print(f"\n特征重要性统计:")
    print(f"  非零重要性特征数: {(feature_importance['importance'] > 0).sum()}")
    print(f"  重要性总和: {feature_importance['importance'].sum():.2f}")
    print(f"  Top 10 特征占比: {feature_importance.head(10)['importance'].sum() / feature_importance['importance'].sum() * 100:.2f}%")

except Exception as e:
    print(f"计算特征重要性时出错: {e}")
    feature_importance = None

# ==================== 7. 生成预测 ====================
print("\n" + "=" * 70)
print("7. 生成预测结果")
print("=" * 70)

# 预测概率
print("正在预测测试集...")
predictions = predictor.predict_proba(test_data)

# 如果返回的是DataFrame，取正类概率
if isinstance(predictions, pd.DataFrame):
    predictions = predictions[1]

print(f"✓ 预测完成")
print(f"\n预测概率统计:")
print(f"  最小值: {predictions.min():.6f}")
print(f"  最大值: {predictions.max():.6f}")
print(f"  平均值: {predictions.mean():.6f}")
print(f"  中位数: {predictions.median():.6f}")
print(f"  标准差: {predictions.std():.6f}")

# ==================== 8. 创建提交文件 ====================
print("\n" + "=" * 70)
print("8. 创建 Kaggle 提交文件")
print("=" * 70)

submission = pd.DataFrame({
    'SK_ID_CURR': test_ids,
    'TARGET': predictions
})

submission.to_csv('submission.csv', index=False)
print(f"✓ 提交文件已保存: submission.csv")
print(f"\n提交文件预览:")
print(submission.head(10))

# ==================== 9. 训练总结 ====================
print("\n" + "=" * 70)
print("训练总结")
print("=" * 70)

print(f"\n✓ 数据集信息:")
print(f"  训练样本: {train_data.shape[0]:,}")
print(f"  测试样本: {test_data.shape[0]:,}")
print(f"  特征数量: {train_data.shape[1] - 1:,}")

print(f"\n✓ 最佳模型:")
print(f"  模型: {best_model}")
print(f"  验证 ROC-AUC: {best_score:.6f}")

print(f"\n✓ 模型统计:")
print(f"  训练的模型数: {len(leaderboard)}")
print(f"  Top 5 模型平均分数: {leaderboard.head(5)['score_val'].mean():.6f}")

print(f"\n✓ 输出文件:")
print(f"  1. submission.csv           - Kaggle 提交文件")
print(f"  2. model_leaderboard.csv    - 模型性能排行榜")
print(f"  3. feature_importance.csv   - 特征重要性")
print(f"  4. autogluon_models/        - 训练好的模型")

print("\n" + "=" * 70)
print("训练流程完成!")
print("=" * 70)
print("\n下一步: 运行 3_analyze_results.py 进行结果分析和可视化")