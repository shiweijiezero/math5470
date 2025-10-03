"""
Home Credit Default Risk - 工具函数
包含数据加载、聚合函数等通用工具
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import os

def load_data(data_path='./data/'):
    """加载所有数据文件"""
    print("加载数据文件...")

    data = {
        'train': pd.read_csv(f'{data_path}application_train.csv'),
        'test': pd.read_csv(f'{data_path}application_test.csv'),
        'bureau': pd.read_csv(f'{data_path}bureau.csv'),
        'bureau_balance': pd.read_csv(f'{data_path}bureau_balance.csv'),
        'previous': pd.read_csv(f'{data_path}previous_application.csv'),
        'pos_cash': pd.read_csv(f'{data_path}POS_CASH_balance.csv'),
        'installments': pd.read_csv(f'{data_path}installments_payments.csv'),
        'credit_card': pd.read_csv(f'{data_path}credit_card_balance.csv')
    }

    print("\n数据加载完成:")
    for name, df in data.items():
        print(f"  {name:15s}: {df.shape}")

    if 'train' in data:
        print(f"\n目标变量分布:")
        print(data['train']['TARGET'].value_counts(normalize=True))

    return data


def aggregate_numeric(df, group_var, df_name):
    """
    聚合数值特征

    Parameters:
    -----------
    df : DataFrame
        要聚合的数据框
    group_var : str
        分组变量(通常是ID)
    df_name : str
        特征前缀名称

    Returns:
    --------
    DataFrame : 聚合后的特征
    """
    # 数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != group_var]

    if not numeric_cols:
        return pd.DataFrame()

    # 定义聚合函数
    agg_dict = {}
    for col in numeric_cols:
        agg_dict[col] = ['mean', 'sum', 'max', 'min', 'std', 'median']

    # 执行聚合
    agg_df = df.groupby(group_var).agg(agg_dict)

    # 重命名列
    agg_df.columns = [f'{df_name}_{col[0]}_{col[1].upper()}' for col in agg_df.columns]
    agg_df = agg_df.reset_index()

    # 添加计数特征
    count_df = df.groupby(group_var).size().reset_index(name=f'{df_name}_COUNT')
    agg_df = agg_df.merge(count_df, on=group_var, how='left')

    return agg_df


def aggregate_categorical(df, group_var, df_name, max_categories=50):
    """
    聚合类别特征

    Parameters:
    -----------
    df : DataFrame
        要聚合的数据框
    group_var : str
        分组变量
    df_name : str
        特征前缀
    max_categories : int
        每个类别特征最多保留的类别数
    """
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    if not categorical_cols:
        return pd.DataFrame()

    agg_list = []

    for col in categorical_cols:
        # 只保留最常见的类别
        top_categories = df[col].value_counts().head(max_categories).index.tolist()

        # One-hot encoding
        temp_df = df[df[col].isin(top_categories)].copy()
        agg_df = temp_df.groupby([group_var, col]).size().unstack(fill_value=0)
        agg_df.columns = [f'{df_name}_{col}_{str(val).replace(" ", "_")}' for val in agg_df.columns]
        agg_df = agg_df.reset_index()

        agg_list.append(agg_df)

    # 合并所有类别特征
    if agg_list:
        result = agg_list[0]
        for df_i in agg_list[1:]:
            result = result.merge(df_i, on=group_var, how='outer')
        return result

    return pd.DataFrame()


def add_time_features(df):
    """添加时间相关特征"""
    df = df.copy()

    # 年龄(转换为正数年份)
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365

    # 工作年限
    df['EMPLOYED_YEARS'] = -df['DAYS_EMPLOYED'] / 365

    # 注册天数
    if 'DAYS_REGISTRATION' in df.columns:
        df['REGISTRATION_YEARS'] = -df['DAYS_REGISTRATION'] / 365

    if 'DAYS_ID_PUBLISH' in df.columns:
        df['ID_PUBLISH_YEARS'] = -df['DAYS_ID_PUBLISH'] / 365

    # 最后一次电话变更
    if 'DAYS_LAST_PHONE_CHANGE' in df.columns:
        df['PHONE_CHANGE_YEARS'] = -df['DAYS_LAST_PHONE_CHANGE'] / 365

    return df


def add_ratio_features(df):
    """添加比率特征"""
    df = df.copy()

    # 信用额度与收入比
    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']

    # 年金与收入比
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']

    # 信用额度与商品价格比
    df['CREDIT_GOODS_RATIO'] = df['AMT_CREDIT'] / df['AMT_GOODS_PRICE']

    # 年金与信用额度比(信用期限的代理变量)
    df['ANNUITY_CREDIT_RATIO'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']

    # 收入与家庭人数比
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']

    # 就业时长与年龄比
    df['EMPLOYED_TO_BIRTH_RATIO'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']

    # 外部评分的组合
    if 'EXT_SOURCE_1' in df.columns:
        df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
        df['EXT_SOURCE_STD'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(axis=1)
        df['EXT_SOURCE_MAX'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].max(axis=1)
        df['EXT_SOURCE_MIN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].min(axis=1)
        df['EXT_SOURCE_PROD'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
        df['EXT_SOURCE_WEIGHTED'] = df['EXT_SOURCE_1'] * 2 + df['EXT_SOURCE_2'] * 1 + df['EXT_SOURCE_3'] * 3

    # 地区评分组合
    if 'REGION_RATING_CLIENT' in df.columns:
        df['REGION_RATING_RATIO'] = df['REGION_RATING_CLIENT'] / df['REGION_RATING_CLIENT_W_CITY']

    return df


def add_interaction_features(df):
    """添加交互特征"""
    df = df.copy()

    # 收入 x 外部评分
    if 'EXT_SOURCE_1' in df.columns:
        df['INCOME_EXT_SOURCE_1'] = df['AMT_INCOME_TOTAL'] * df['EXT_SOURCE_1']
        df['INCOME_EXT_SOURCE_2'] = df['AMT_INCOME_TOTAL'] * df['EXT_SOURCE_2']
        df['INCOME_EXT_SOURCE_3'] = df['AMT_INCOME_TOTAL'] * df['EXT_SOURCE_3']

    # 信用额度 x 外部评分
    if 'EXT_SOURCE_1' in df.columns:
        df['CREDIT_EXT_SOURCE_1'] = df['AMT_CREDIT'] * df['EXT_SOURCE_1']
        df['CREDIT_EXT_SOURCE_2'] = df['AMT_CREDIT'] * df['EXT_SOURCE_2']

    # 年龄 x 收入
    df['AGE_INCOME'] = (-df['DAYS_BIRTH'] / 365) * df['AMT_INCOME_TOTAL']

    # 就业年限 x 收入
    df['EMPLOYED_INCOME'] = (-df['DAYS_EMPLOYED'] / 365) * df['AMT_INCOME_TOTAL']

    return df


def add_flag_features(df):
    """添加标志特征"""
    df = df.copy()

    # 文档缺失标志
    doc_cols = [col for col in df.columns if 'FLAG_DOCUMENT' in col]
    df['DOCS_COUNT'] = df[doc_cols].sum(axis=1)
    df['HAS_ANY_DOC'] = (df['DOCS_COUNT'] > 0).astype(int)

    # 联系方式标志
    contact_cols = [col for col in df.columns if 'FLAG_' in col and 'PHONE' in col or 'EMAIL' in col or 'MOBILE' in col]
    if contact_cols:
        df['CONTACT_COUNT'] = df[contact_cols].sum(axis=1)

    # 异常值标志
    df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)

    return df


def save_features(df, filename):
    """保存特征到文件"""
    df.to_csv(filename, index=False)
    print(f"特征已保存到: {filename}")
    print(f"形状: {df.shape}")
    print(f"文件大小: {os.path.getsize(filename) / 1024**2:.2f} MB")


