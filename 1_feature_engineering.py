"""
Home Credit Default Risk - 改进的特征工程
减少冗余，增加深度特征
"""
import gc
from utils import *

print("=" * 70)
print("HOME CREDIT DEFAULT RISK - 改进的特征工程")
print("=" * 70)

# ==================== 1. 加载数据 ====================
data = load_data('./data/')
train = data['train']
test = data['test']
bureau = data['bureau']
bureau_balance = data['bureau_balance']
previous = data['previous']
pos_cash = data['pos_cash']
installments = data['installments']
credit_card = data['credit_card']

print(f"\n开始特征工程...")

# ==================== 辅助函数：智能聚合 ====================
def smart_aggregate(df, group_col, prefix):
    """
    智能聚合 - 根据列的特性选择合适的统计量，减少冗余
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != group_col]

    if not numeric_cols:
        return pd.DataFrame({group_col: df[group_col].unique()})

    agg_dict = {}

    for col in numeric_cols:
        # 根据列名选择合适的聚合方式
        if 'AMT_' in col or 'AMT' in col:
            # 金额类：均值、最大值、总和
            agg_dict[col] = ['mean', 'max', 'sum']
        elif 'CNT_' in col or 'CNT' in col:
            # 计数类：总和、最大值
            agg_dict[col] = ['sum', 'max']
        elif 'DAYS_' in col or 'DAYS' in col:
            # 天数类：最值、均值
            agg_dict[col] = ['max', 'min', 'mean']
        elif col.endswith('_BINARY') or '_BINARY' in col or 'FLAG' in col:
            # 二值特征：总和、均值
            agg_dict[col] = ['sum', 'mean']
        elif 'RATIO' in col or 'RATE' in col or 'PCT' in col:
            # 比例类：均值、中位数
            agg_dict[col] = ['mean', 'median']
        else:
            # 其他：均值、标准差
            agg_dict[col] = ['mean', 'std']

    # 执行聚合
    agg_df = df.groupby(group_col).agg(agg_dict)

    # 重命名列
    agg_df.columns = [f'{prefix}_{col}_{stat}'.upper()
                      for col, stat in agg_df.columns]

    # 添加计数
    agg_df[f'{prefix}_COUNT'] = df.groupby(group_col).size()

    return agg_df.reset_index()


# ==================== 2. 处理主表 ====================
print("\n" + "=" * 70)
print("处理主表 (application)")
print("=" * 70)

def process_application(df):
    """处理主表特征 - 添加领域知识特征"""
    df = df.copy()

    # 处理异常值
    df['DAYS_EMPLOYED'].replace(365243, np.nan, inplace=True)

    # 基础特征（从 utils.py）
    df = add_time_features(df)
    df = add_ratio_features(df)
    df = add_interaction_features(df)
    df = add_flag_features(df)

    # ========== 深度特征：领域知识 ==========

    # 1. DTI (Debt-to-Income Ratio) - 债务收入比
    df['DTI_RATIO'] = (df['AMT_ANNUITY'] * 12) / df['AMT_INCOME_TOTAL']

    # 2. 信用期限估计(月)
    df['CREDIT_TERM_MONTHS'] = df['AMT_CREDIT'] / (df['AMT_ANNUITY'] + 1)

    # 3. 年金负担率(月供占月收入的比例)
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] / 12 + 1)

    # 4. 信用额度合理性（相对年收入倍数）
    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)

    # 5. 商品价格差异比例
    df['GOODS_CREDIT_DIFF_RATIO'] = (df['AMT_GOODS_PRICE'] - df['AMT_CREDIT']) / (df['AMT_GOODS_PRICE'] + 1)

    # 6. 首付比例
    df['DOWN_PAYMENT_RATIO'] = (df['AMT_GOODS_PRICE'] - df['AMT_CREDIT']) / (df['AMT_GOODS_PRICE'] + 1)

    # 7. 家庭收入负担
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1)
    df['CHILDREN_RATIO'] = df['CNT_CHILDREN'] / (df['CNT_FAM_MEMBERS'] + 1)

    # 8. 就业稳定性评分（就业年限）
    df['EMPLOYMENT_YEARS'] = -df['DAYS_EMPLOYED'] / 365
    df['EMPLOYMENT_STABILITY_SCORE'] = np.clip(df['EMPLOYMENT_YEARS'], 0, 20)

    # 9. 年龄相关
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
    df['AGE_EMPLOYED_RATIO'] = df['EMPLOYMENT_YEARS'] / (df['AGE_YEARS'] + 1)

    # 10. 外部数据查询完整度
    ext_cols = [col for col in df.columns if 'AMT_REQ_CREDIT_BUREAU' in col]
    if ext_cols:
        df['EXT_SOURCE_QUERIES_TOTAL'] = df[ext_cols].sum(axis=1)

    # 11. 外部评分组合
    ext_source_cols = [col for col in df.columns if 'EXT_SOURCE' in col and col.startswith('EXT_SOURCE_')]
    if len(ext_source_cols) >= 2:
        df['EXT_SOURCE_MEAN'] = df[ext_source_cols].mean(axis=1)
        df['EXT_SOURCE_STD'] = df[ext_source_cols].std(axis=1)
        df['EXT_SOURCE_PROD'] = df[ext_source_cols].prod(axis=1)

    return df

train_processed = process_application(train)
test_processed = process_application(test)

print(f"处理后训练集形状: {train_processed.shape}")
print(f"处理后测试集形状: {test_processed.shape}")

# ==================== 3. 处理 Bureau 数据 ====================
print("\n" + "=" * 70)
print("处理 Bureau (信用局数据)")
print("=" * 70)

def process_bureau(bureau_df, bureau_balance_df):
    """处理信用局数据 - 添加信用评分"""

    # 3.1 Bureau Balance 聚合
    print("  聚合 Bureau Balance...")
    bb_agg = smart_aggregate(bureau_balance_df, 'SK_ID_BUREAU', 'BB')

    # Bureau Balance 状态统计
    bb_status = bureau_balance_df.groupby('SK_ID_BUREAU')['STATUS'].value_counts().unstack(fill_value=0)
    bb_status.columns = [f'BB_STATUS_{col}' for col in bb_status.columns]
    bb_status = bb_status.reset_index()

    # 合并到 bureau
    bureau_df = bureau_df.merge(bb_agg, on='SK_ID_BUREAU', how='left')
    bureau_df = bureau_df.merge(bb_status, on='SK_ID_BUREAU', how='left')

    # 3.2 深度特征：信用评分
    print("  构建信用评分特征...")

    # 活跃状态评分
    bureau_df['CREDIT_ACTIVE_SCORE'] = (
            (bureau_df['CREDIT_ACTIVE'] == 'Closed').astype(int) * 100 +
            (bureau_df['CREDIT_ACTIVE'] == 'Active').astype(int) * 50 +
            (bureau_df['CREDIT_ACTIVE'] == 'Sold').astype(int) * 30
    )

    # 逾期惩罚
    bureau_df['OVERDUE_PENALTY'] = np.clip(bureau_df['CREDIT_DAY_OVERDUE'] / 30, 0, 5) * (-20)

    # 信用使用率
    bureau_df['CREDIT_UTILIZATION'] = bureau_df['AMT_CREDIT_SUM_DEBT'] / (bureau_df['AMT_CREDIT_SUM'] + 1)
    bureau_df['CREDIT_UTIL_SCORE'] = (
            (bureau_df['CREDIT_UTILIZATION'] < 0.3).astype(int) * 50 +
            ((bureau_df['CREDIT_UTILIZATION'] >= 0.3) & (bureau_df['CREDIT_UTILIZATION'] < 0.7)).astype(int) * 30 +
            (bureau_df['CREDIT_UTILIZATION'] >= 0.7).astype(int) * 10
    )

    # 信用历史长度评分
    bureau_df['CREDIT_LENGTH_YEARS'] = -bureau_df['DAYS_CREDIT'] / 365
    bureau_df['CREDIT_LENGTH_SCORE'] = np.clip(bureau_df['CREDIT_LENGTH_YEARS'] * 5, 0, 50)

    # 综合信用评分
    bureau_df['BUREAU_CREDIT_SCORE'] = (
            bureau_df['CREDIT_ACTIVE_SCORE'] +
            bureau_df['OVERDUE_PENALTY'] +
            bureau_df['CREDIT_UTIL_SCORE'] +
            bureau_df['CREDIT_LENGTH_SCORE']
    )

    # 其他有用的二值特征
    bureau_df['BUREAU_ACTIVE_BINARY'] = (bureau_df['CREDIT_ACTIVE'] == 'Active').astype(int)
    bureau_df['BUREAU_OVERDUE_BINARY'] = (bureau_df['CREDIT_DAY_OVERDUE'] > 0).astype(int)

    # 信用类型
    bureau_df['BUREAU_CREDIT_TYPE_CONSUMER'] = (bureau_df['CREDIT_TYPE'] == 'Consumer credit').astype(int)
    bureau_df['BUREAU_CREDIT_TYPE_CARD'] = (bureau_df['CREDIT_TYPE'] == 'Credit card').astype(int)
    bureau_df['BUREAU_CREDIT_TYPE_MORTGAGE'] = (bureau_df['CREDIT_TYPE'] == 'Mortgage').astype(int)

    # 3.3 智能聚合
    print("  按客户聚合 Bureau 特征...")
    bureau_agg = smart_aggregate(bureau_df, 'SK_ID_CURR', 'BUREAU')

    # 分别聚合活跃和关闭的贷款
    bureau_active = bureau_df[bureau_df['CREDIT_ACTIVE'] == 'Active']
    if len(bureau_active) > 0:
        bureau_active_agg = smart_aggregate(bureau_active, 'SK_ID_CURR', 'BUREAU_ACTIVE')
        bureau_agg = bureau_agg.merge(bureau_active_agg, on='SK_ID_CURR', how='left')

    return bureau_agg

bureau_features = process_bureau(bureau, bureau_balance)
print(f"Bureau 特征形状: {bureau_features.shape}")

# ==================== 4. 处理 Previous Application ====================
print("\n" + "=" * 70)
print("处理 Previous Application (历史申请)")
print("=" * 70)

def process_previous(prev_df):
    """处理历史申请数据"""

    print("  构建 Previous 特征...")

    # 申请与批准差异
    prev_df['PREV_APP_CREDIT_RATIO'] = prev_df['AMT_APPLICATION'] / (prev_df['AMT_CREDIT'] + 1)
    prev_df['PREV_APP_CREDIT_DIFF'] = prev_df['AMT_APPLICATION'] - prev_df['AMT_CREDIT']

    # 首付比例
    prev_df['PREV_DOWN_PAYMENT_RATIO'] = prev_df['AMT_DOWN_PAYMENT'] / (prev_df['AMT_APPLICATION'] + 1)

    # 年金负担
    prev_df['PREV_ANNUITY_RATIO'] = prev_df['AMT_ANNUITY'] / (prev_df['AMT_APPLICATION'] + 1)

    # 申请状态
    prev_df['PREV_APPROVED'] = (prev_df['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
    prev_df['PREV_REFUSED'] = (prev_df['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)

    # 申请成功率（后面会聚合）
    prev_df['PREV_SUCCESS'] = prev_df['PREV_APPROVED']

    # 智能聚合
    print("  按客户聚合 Previous 特征...")
    prev_agg = smart_aggregate(prev_df, 'SK_ID_CURR', 'PREV')

    # 计算申请成功率
    prev_status = prev_df.groupby('SK_ID_CURR').agg({
        'PREV_APPROVED': 'sum',
        'PREV_REFUSED': 'sum'
    })
    prev_status['PREV_SUCCESS_RATE'] = prev_status['PREV_APPROVED'] / (prev_status['PREV_APPROVED'] + prev_status['PREV_REFUSED'] + 1)
    prev_agg = prev_agg.merge(prev_status[['PREV_SUCCESS_RATE']], on='SK_ID_CURR', how='left')

    return prev_agg

previous_features = process_previous(previous)
print(f"Previous 特征形状: {previous_features.shape}")

# ==================== 5. 处理 POS_CASH Balance ====================
print("\n" + "=" * 70)
print("处理 POS_CASH Balance")
print("=" * 70)

def process_pos_cash(pos_df):
    """处理POS和现金贷款余额"""

    print("  构建 POS_CASH 特征...")

    # 分期完成情况
    pos_df['POS_COMPLETED'] = (pos_df['CNT_INSTALMENT_FUTURE'] == 0).astype(int)
    pos_df['POS_REMAINING_RATIO'] = pos_df['CNT_INSTALMENT_FUTURE'] / (pos_df['CNT_INSTALMENT'] + 1)

    # DPD
    pos_df['POS_DPD_BINARY'] = (pos_df['SK_DPD'] > 0).astype(int)
    pos_df['POS_DPD_DEF_BINARY'] = (pos_df['SK_DPD_DEF'] > 0).astype(int)

    # 智能聚合
    print("  按客户聚合 POS_CASH 特征...")
    pos_agg = smart_aggregate(pos_df, 'SK_ID_CURR', 'POS')

    return pos_agg

pos_features = process_pos_cash(pos_cash)
print(f"POS_CASH 特征形状: {pos_features.shape}")

# ==================== 6. 处理 Installments Payments ====================
print("\n" + "=" * 70)
print("处理 Installments Payments (分期付款)")
print("=" * 70)

def process_installments(inst_df):
    """处理分期付款历史 - 添加还款行为分析"""

    print("  构建 Installments 特征...")

    # 付款比例
    inst_df['INST_PAYMENT_RATIO'] = inst_df['AMT_PAYMENT'] / (inst_df['AMT_INSTALMENT'] + 1)

    # 付款差异
    inst_df['INST_PAYMENT_DIFF'] = inst_df['AMT_INSTALMENT'] - inst_df['AMT_PAYMENT']
    inst_df['INST_UNDERPAYMENT'] = (inst_df['INST_PAYMENT_DIFF'] > 0).astype(int)

    # DPD (Days Past Due) - 逾期天数
    inst_df['INST_DPD'] = inst_df['DAYS_ENTRY_PAYMENT'] - inst_df['DAYS_INSTALMENT']
    inst_df['INST_DPD'] = inst_df['INST_DPD'].apply(lambda x: x if x > 0 else 0)
    inst_df['INST_DPD_BINARY'] = (inst_df['INST_DPD'] > 0).astype(int)

    # ========== 深度特征：还款行为评分 ==========

    # 还款准时性评分
    inst_df['PAYMENT_SCORE'] = (
            (inst_df['INST_DPD'] == 0).astype(int) * 100 +
            ((inst_df['INST_DPD'] > 0) & (inst_df['INST_DPD'] <= 5)).astype(int) * 50 +
            ((inst_df['INST_DPD'] > 5) & (inst_df['INST_DPD'] <= 30)).astype(int) * 20 -
            (inst_df['INST_DPD'] > 30).astype(int) * 50
    )

    # 还款金额模式
    inst_df['PAYMENT_PATTERN'] = (
            (inst_df['INST_PAYMENT_RATIO'] > 1.0).astype(int) * 2 +
            ((inst_df['INST_PAYMENT_RATIO'] >= 0.95) & (inst_df['INST_PAYMENT_RATIO'] <= 1.0)).astype(int) * 1 +
            (inst_df['INST_PAYMENT_RATIO'] < 0.95).astype(int) * (-1)
    )

    # 智能聚合
    print("  按客户聚合 Installments 特征...")
    inst_agg = smart_aggregate(inst_df, 'SK_ID_CURR', 'INST')

    # 最近还款行为（最近12期）
    inst_recent = inst_df.sort_values('DAYS_INSTALMENT').groupby('SK_ID_CURR').tail(12)
    inst_recent_agg = inst_recent.groupby('SK_ID_CURR').agg({
        'PAYMENT_SCORE': 'mean',
        'INST_DPD_BINARY': 'sum',
        'INST_PAYMENT_RATIO': 'mean'
    })
    inst_recent_agg.columns = ['INST_RECENT_PAYMENT_SCORE', 'INST_RECENT_DPD_COUNT', 'INST_RECENT_PAYMENT_RATIO']
    inst_agg = inst_agg.merge(inst_recent_agg, on='SK_ID_CURR', how='left')

    return inst_agg

installments_features = process_installments(installments)
print(f"Installments 特征形状: {installments_features.shape}")

# ==================== 7. 处理 Credit Card Balance ====================
print("\n" + "=" * 70)
print("处理 Credit Card Balance (信用卡余额)")
print("=" * 70)

def process_credit_card(cc_df):
    """处理信用卡余额数据"""

    print("  构建 Credit Card 特征...")

    # 信用卡使用率
    cc_df['CC_BALANCE_LIMIT_RATIO'] = cc_df['AMT_BALANCE'] / (cc_df['AMT_CREDIT_LIMIT_ACTUAL'] + 1)

    # 提现比例
    cc_df['CC_DRAWINGS_RATIO'] = cc_df['AMT_DRAWINGS_CURRENT'] / (cc_df['AMT_CREDIT_LIMIT_ACTUAL'] + 1)

    # 最低还款
    cc_df['CC_MIN_PAYMENT_RATIO'] = cc_df['AMT_PAYMENT_CURRENT'] / (cc_df['AMT_INST_MIN_REGULARITY'] + 1)

    # DPD
    cc_df['CC_DPD_BINARY'] = (cc_df['SK_DPD'] > 0).astype(int)

    # 智能聚合
    print("  按客户聚合 Credit Card 特征...")
    cc_agg = smart_aggregate(cc_df, 'SK_ID_CURR', 'CC')

    # 最近信用卡使用（最近12个月）
    cc_recent = cc_df.sort_values('MONTHS_BALANCE').groupby('SK_ID_CURR').tail(12)
    cc_recent_agg = cc_recent.groupby('SK_ID_CURR').agg({
        'CC_BALANCE_LIMIT_RATIO': 'mean',
        'CC_DPD_BINARY': 'sum'
    })
    cc_recent_agg.columns = ['CC_RECENT_UTILIZATION', 'CC_RECENT_DPD_COUNT']
    cc_agg = cc_agg.merge(cc_recent_agg, on='SK_ID_CURR', how='left')

    return cc_agg

credit_card_features = process_credit_card(credit_card)
print(f"Credit Card 特征形状: {credit_card_features.shape}")

# ==================== 8. 跨表交互特征 ====================
print("\n" + "=" * 70)
print("创建跨表交互特征")
print("=" * 70)

def create_interaction_features(base_df, bureau_agg, previous_agg):
    """创建跨表交互特征"""

    df = base_df[['SK_ID_CURR', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY']].copy()

    # 合并必要的聚合特征
    bureau_cols = ['SK_ID_CURR', 'BUREAU_COUNT']
    if 'BUREAU_AMT_CREDIT_SUM_MEAN' in bureau_agg.columns:
        bureau_cols.append('BUREAU_AMT_CREDIT_SUM_MEAN')
    df = df.merge(bureau_agg[bureau_cols], on='SK_ID_CURR', how='left')

    prev_cols = ['SK_ID_CURR', 'PREV_COUNT']
    if 'PREV_AMT_CREDIT_MEAN' in previous_agg.columns:
        prev_cols.append('PREV_AMT_CREDIT_MEAN')
    df = df.merge(previous_agg[prev_cols], on='SK_ID_CURR', how='left')

    # 交互特征
    # 1. 当前申请 vs 历史平均
    if 'BUREAU_AMT_CREDIT_SUM_MEAN' in df.columns:
        df['CURRENT_VS_BUREAU_CREDIT'] = df['AMT_CREDIT'] / (df['BUREAU_AMT_CREDIT_SUM_MEAN'] + 1)

    if 'PREV_AMT_CREDIT_MEAN' in df.columns:
        df['CURRENT_VS_PREV_CREDIT'] = df['AMT_CREDIT'] / (df['PREV_AMT_CREDIT_MEAN'] + 1)

    # 2. 信用活跃度
    df['CREDIT_ACTIVITY_TOTAL'] = df['BUREAU_COUNT'].fillna(0) + df['PREV_COUNT'].fillna(0)

    # 3. 收入与历史信用的关系
    if 'BUREAU_AMT_CREDIT_SUM_MEAN' in df.columns:
        df['INCOME_VS_BUREAU_CREDIT'] = df['AMT_INCOME_TOTAL'] / (df['BUREAU_AMT_CREDIT_SUM_MEAN'] + 1)

    # 保留有用的列
    interaction_cols = ['SK_ID_CURR'] + [col for col in df.columns if col.startswith(('CURRENT_', 'CREDIT_', 'INCOME_'))]

    return df[interaction_cols]

interaction_features = create_interaction_features(train_processed, bureau_features, previous_features)
print(f"交互特征形状: {interaction_features.shape}")

# ==================== 9. 合并所有特征 ====================
print("\n" + "=" * 70)
print("合并所有特征到主表")
print("=" * 70)

def merge_all_features(base_df, feature_list):
    """合并所有特征"""
    result = base_df.copy()

    for features in feature_list:
        print(f"  合并特征: {features.shape}")
        result = result.merge(features, on='SK_ID_CURR', how='left')

    return result

# 合并训练集
print("\n合并训练集特征:")
train_final = merge_all_features(
    train_processed,
    [bureau_features, previous_features, pos_features,
     installments_features, credit_card_features, interaction_features]
)

# 合并测试集
print("\n合并测试集特征:")
test_interaction = create_interaction_features(test_processed, bureau_features, previous_features)
test_final = merge_all_features(
    test_processed,
    [bureau_features, previous_features, pos_features,
     installments_features, credit_card_features, test_interaction]
)

print(f"\n最终训练集形状: {train_final.shape}")
print(f"最终测试集形状: {test_final.shape}")

# ==================== 10. 数据清理 ====================
print("\n" + "=" * 70)
print("数据清理")
print("=" * 70)

# 填充无穷值
print("处理无穷值...")
train_final = train_final.replace([np.inf, -np.inf], np.nan)
test_final = test_final.replace([np.inf, -np.inf], np.nan)

# ==================== 11. 保存特征 ====================
print("\n" + "=" * 70)
print("保存特征文件")
print("=" * 70)

train_final.to_csv('train_features.csv', index=False)
test_final.to_csv('test_features.csv', index=False)

print(f"\n✓ 训练集特征已保存: train_features.csv")
print(f"  形状: {train_final.shape}")
print(f"  特征数: {train_final.shape[1] - 2}")  # 减去 SK_ID_CURR 和 TARGET

print(f"\n✓ 测试集特征已保存: test_features.csv")
print(f"  形状: {test_final.shape}")
print(f"  特征数: {test_final.shape[1] - 1}")  # 减去 SK_ID_CURR

# 保存特征名称列表
feature_names = [col for col in train_final.columns if col not in ['SK_ID_CURR', 'TARGET']]
with open('feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_names))
print(f"\n✓ 特征名称列表已保存: feature_names.txt")


# ==================== 12. 特征分析总结 ====================
print("\n" + "=" * 70)
print("特征工程总结")
print("=" * 70)

print(f"\n📊 数据集统计:")
print(f"  训练样本数: {train_final.shape[0]:,}")
print(f"  测试样本数: {test_final.shape[0]:,}")
print(f"  最终特征数: {len(feature_names):,}")

print(f"\n🎯 目标变量分布:")
target_dist = train_final['TARGET'].value_counts(normalize=True)
print(f"  类别 0 (正常): {target_dist[0]:.4f} ({int(target_dist[0]*len(train_final)):,} 样本)")
print(f"  类别 1 (违约): {target_dist[1]:.4f} ({int(target_dist[1]*len(train_final)):,} 样本)")

print(f"\n📈 特征类型分布:")
numeric_features = train_final.select_dtypes(include=[np.number]).columns.tolist()
numeric_features = [col for col in numeric_features if col not in ['SK_ID_CURR', 'TARGET']]
categorical_features = train_final.select_dtypes(include=['object']).columns.tolist()
categorical_features = [col for col in categorical_features if col != 'SK_ID_CURR']

print(f"  数值特征: {len(numeric_features):,}")
print(f"  类别特征: {len(categorical_features):,}")

print(f"\n🔍 特征来源统计:")
feature_sources = {
    'APPLICATION (主表)': len([f for f in feature_names if not any(x in f for x in ['BUREAU', 'PREV', 'POS', 'INST', 'CC', 'CURRENT_', 'CREDIT_ACTIVITY'])]),
    'BUREAU (信用局)': len([f for f in feature_names if 'BUREAU' in f]),
    'PREVIOUS (历史申请)': len([f for f in feature_names if 'PREV' in f]),
    'POS_CASH (分期)': len([f for f in feature_names if 'POS' in f]),
    'INSTALLMENTS (还款)': len([f for f in feature_names if 'INST' in f]),
    'CREDIT_CARD (信用卡)': len([f for f in feature_names if 'CC' in f and 'CREDIT_ACTIVITY' not in f]),
    'INTERACTION (交互)': len([f for f in feature_names if any(x in f for x in ['CURRENT_VS', 'CREDIT_ACTIVITY', 'INCOME_VS'])])
}

for source, count in feature_sources.items():
    print(f"  {source:25s}: {count:4d} 特征 ({count/len(feature_names)*100:5.1f}%)")

print(f"\n⚠️ 缺失值情况 (Top 10):")
missing_ratio = (train_final.isnull().sum() / len(train_final) * 100).sort_values(ascending=False)
missing_top10 = missing_ratio.head(10)
for col, ratio in missing_top10.items():
    if col not in ['SK_ID_CURR', 'TARGET']:
        print(f"  {col:50s}: {ratio:6.2f}%")
print(f"\n✓ 特征工程完成!")