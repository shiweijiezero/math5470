import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autogluon.tabular import TabularPredictor
import warnings
warnings.filterwarnings('ignore')

# ==================== 数据加载 ====================
print("=" * 50)
print("1. 加载数据...")
print("=" * 50)

# 加载主表
train = pd.read_csv('application_train.csv')
test = pd.read_csv('application_test.csv')

print(f"训练集形状: {train.shape}")
print(f"测试集形状: {test.shape}")
print(f"目标变量分布:\n{train['TARGET'].value_counts(normalize=True)}")

# 加载辅助表
bureau = pd.read_csv('bureau.csv')
bureau_balance = pd.read_csv('bureau_balance.csv')
previous = pd.read_csv('previous_application.csv')
pos_cash = pd.read_csv('POS_CASH_balance.csv')
installments = pd.read_csv('installments_payments.csv')
credit_card = pd.read_csv('credit_card_balance.csv')

print(f"\n辅助表形状:")
print(f"  - bureau: {bureau.shape}")
print(f"  - bureau_balance: {bureau_balance.shape}")
print(f"  - previous: {previous.shape}")
print(f"  - pos_cash: {pos_cash.shape}")
print(f"  - installments: {installments.shape}")
print(f"  - credit_card: {credit_card.shape}")

# ==================== 特征工程 ====================
print("\n" + "=" * 50)
print("2. 特征工程...")
print("=" * 50)

def agg_numeric(df, group_var, df_name):
    """聚合数值特征"""
    agg_funcs = ['mean', 'sum', 'max', 'min', 'std']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != group_var]

    agg_dict = {col: agg_funcs for col in numeric_cols}
    agg_df = df.groupby(group_var).agg(agg_dict)
    agg_df.columns = [f'{df_name}_{col[0]}_{col[1].upper()}' for col in agg_df.columns]
    agg_df = agg_df.reset_index()
    return agg_df

def agg_categorical(df, group_var, df_name):
    """聚合类别特征"""
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    agg_list = []
    for col in categorical_cols:
        agg_df = df.groupby([group_var, col]).size().unstack(fill_value=0)
        agg_df.columns = [f'{df_name}_{col}_{val}' for val in agg_df.columns]
        agg_df = agg_df.reset_index()
        agg_list.append(agg_df)

    if agg_list:
        result = agg_list[0]
        for df_i in agg_list[1:]:
            result = result.merge(df_i, on=group_var, how='left')
        return result
    return pd.DataFrame()

# 处理 Bureau 数据
print("处理 Bureau 数据...")
bureau_agg_num = agg_numeric(bureau, 'SK_ID_CURR', 'BUREAU')
bureau_agg_cat = agg_categorical(bureau, 'SK_ID_CURR', 'BUREAU')
bureau_agg = bureau_agg_num.merge(bureau_agg_cat, on='SK_ID_CURR', how='left') if not bureau_agg_cat.empty else bureau_agg_num

# Bureau Balance
bureau_balance_agg = agg_numeric(bureau_balance, 'SK_ID_BUREAU', 'BB')
bureau = bureau.merge(bureau_balance_agg, on='SK_ID_BUREAU', how='left')
bureau_agg_new = agg_numeric(bureau, 'SK_ID_CURR', 'BUREAU_BB')
bureau_agg = bureau_agg.merge(bureau_agg_new, on='SK_ID_CURR', how='left')

# 处理 Previous Application
print("处理 Previous Application 数据...")
prev_agg_num = agg_numeric(previous, 'SK_ID_CURR', 'PREV')
prev_agg_cat = agg_categorical(previous, 'SK_ID_CURR', 'PREV')
prev_agg = prev_agg_num.merge(prev_agg_cat, on='SK_ID_CURR', how='left') if not prev_agg_cat.empty else prev_agg_num

# 处理 POS_CASH Balance
print("处理 POS_CASH 数据...")
pos_agg = agg_numeric(pos_cash, 'SK_ID_CURR', 'POS')

# 处理 Installments Payments
print("处理 Installments 数据...")
installments['PAYMENT_PERC'] = installments['AMT_PAYMENT'] / installments['AMT_INSTALMENT']
installments['PAYMENT_DIFF'] = installments['AMT_INSTALMENT'] - installments['AMT_PAYMENT']
installments['DPD'] = installments['DAYS_ENTRY_PAYMENT'] - installments['DAYS_INSTALMENT']
installments['DBD'] = installments['DAYS_INSTALMENT'] - installments['DAYS_ENTRY_PAYMENT']
installments['DPD'] = installments['DPD'].apply(lambda x: x if x > 0 else 0)
installments['DBD'] = installments['DBD'].apply(lambda x: x if x > 0 else 0)
inst_agg = agg_numeric(installments, 'SK_ID_CURR', 'INST')

# 处理 Credit Card Balance
print("处理 Credit Card 数据...")
credit_card['BALANCE_LIMIT_RATIO'] = credit_card['AMT_BALANCE'] / credit_card['AMT_CREDIT_LIMIT_ACTUAL']
cc_agg = agg_numeric(credit_card, 'SK_ID_CURR', 'CC')

# 合并所有特征
print("合并所有特征...")
train_final = train.copy()
test_final = test.copy()

for df_agg in [bureau_agg, prev_agg, pos_agg, inst_agg, cc_agg]:
    train_final = train_final.merge(df_agg, on='SK_ID_CURR', how='left')
    test_final = test_final.merge(df_agg, on='SK_ID_CURR', how='left')

print(f"\n最终训练集形状: {train_final.shape}")
print(f"最终测试集形状: {test_final.shape}")

# 处理异常值
train_final = train_final[train_final['CODE_GENDER'] != 'XNA']
train_final['DAYS_EMPLOYED'].replace(365243, np.nan, inplace=True)
test_final['DAYS_EMPLOYED'].replace(365243, np.nan, inplace=True)

# 创建新特征
train_final['CREDIT_INCOME_RATIO'] = train_final['AMT_CREDIT'] / train_final['AMT_INCOME_TOTAL']
train_final['ANNUITY_INCOME_RATIO'] = train_final['AMT_ANNUITY'] / train_final['AMT_INCOME_TOTAL']
train_final['CREDIT_TERM'] = train_final['AMT_ANNUITY'] / train_final['AMT_CREDIT']
train_final['DAYS_EMPLOYED_PERCENT'] = train_final['DAYS_EMPLOYED'] / train_final['DAYS_BIRTH']

test_final['CREDIT_INCOME_RATIO'] = test_final['AMT_CREDIT'] / test_final['AMT_INCOME_TOTAL']
test_final['ANNUITY_INCOME_RATIO'] = test_final['AMT_ANNUITY'] / test_final['AMT_INCOME_TOTAL']
test_final['CREDIT_TERM'] = test_final['AMT_ANNUITY'] / test_final['AMT_CREDIT']
test_final['DAYS_EMPLOYED_PERCENT'] = test_final['DAYS_EMPLOYED'] / test_final['DAYS_BIRTH']

# ==================== AutoGluon 训练 ====================
print("\n" + "=" * 50)
print("3. 开始 AutoGluon 训练...")
print("=" * 50)

# 准备训练数据
train_data = train_final.drop(['SK_ID_CURR'], axis=1)
test_data = test_final.drop(['SK_ID_CURR'], axis=1)

# 创建预测器
predictor = TabularPredictor(
    label='TARGET',
    eval_metric='roc_auc',
    path='./autogluon_models',
    problem_type='binary'
)

# 训练模型
predictor.fit(
    train_data,
    time_limit=600,  # 10分钟训练时间,可根据需要调整
    presets='best_quality',  # 可选: 'medium_quality', 'good_quality', 'best_quality'
    num_bag_folds=5,
    num_bag_sets=1,
    num_stack_levels=1
)

# ==================== 特征重要性分析 ====================
print("\n" + "=" * 50)
print("4. 特征重要性分析...")
print("=" * 50)

# 获取特征重要性
feature_importance = predictor.feature_importance(train_data)
print("\n前30个最重要特征:")
print(feature_importance.head(30))

# 可视化特征重要性
plt.figure(figsize=(10, 12))
feature_importance.head(30).plot(kind='barh')
plt.title('Top 30 Feature Importance', fontsize=16)
plt.xlabel('Importance Score', fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("\n特征重要性图已保存为 'feature_importance.png'")

# ==================== 模型 Leaderboard ====================
print("\n" + "=" * 50)
print("5. 模型 Leaderboard")
print("=" * 50)

# 获取模型排行榜
leaderboard = predictor.leaderboard(train_data, silent=True)
print("\n模型性能排行榜:")
print(leaderboard)

# 保存排行榜
leaderboard.to_csv('model_leaderboard.csv', index=False)
print("\nLeaderboard已保存为 'model_leaderboard.csv'")

# 可视化模型性能
plt.figure(figsize=(12, 6))
top_models = leaderboard.head(10)
plt.barh(range(len(top_models)), top_models['score_val'])
plt.yticks(range(len(top_models)), top_models['model'])
plt.xlabel('Validation ROC-AUC Score', fontsize=12)
plt.title('Top 10 Models Performance', fontsize=16)
plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
print("模型性能图已保存为 'model_performance.png'")

# ==================== 预测 ====================
print("\n" + "=" * 50)
print("6. 生成预测结果...")
print("=" * 50)

# 对测试集进行预测
predictions = predictor.predict_proba(test_data)
if isinstance(predictions, pd.DataFrame):
    predictions = predictions[1]  # 获取正类概率

# 创建提交文件
submission = pd.DataFrame({
    'SK_ID_CURR': test_final['SK_ID_CURR'],
    'TARGET': predictions
})

submission.to_csv('submission.csv', index=False)
print("预测结果已保存为 'submission.csv'")
print(f"预测分数统计:\n{submission['TARGET'].describe()}")

# ==================== 总结 ====================
print("\n" + "=" * 50)
print("7. 训练总结")
print("=" * 50)

best_model = leaderboard.iloc[0]['model']
best_score = leaderboard.iloc[0]['score_val']

print(f"✓ 最佳模型: {best_model}")
print(f"✓ 验证集 ROC-AUC: {best_score:.6f}")
print(f"✓ 总特征数: {train_data.shape[1] - 1}")
print(f"✓ 训练样本数: {train_data.shape[0]}")
print(f"✓ 测试样本数: {test_data.shape[0]}")
print("\n输出文件:")
print("  - submission.csv (提交文件)")
print("  - feature_importance.png (特征重要性图)")
print("  - model_performance.png (模型性能图)")
print("  - model_leaderboard.csv (模型排行榜)")

print("\n" + "=" * 50)
print("完成!")
print("=" * 50)