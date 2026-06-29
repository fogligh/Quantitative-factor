# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 因子评估与筛选
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, spearmanr

def winsorize_data(data, limits=(0.01, 0.99)):
    """缩尾处理"""
    data_w = data.copy()
    for i in range(data.shape[1]):
        lower = np.percentile(data[:, i], limits[0] * 100)
        upper = np.percentile(data[:, i], limits[1] * 100)
        data_w[:, i] = np.clip(data[:, i], lower, upper)
    return data_w

def evaluate_single_factor(X, y, factor_name, factor_idx):
    """评估单个因子"""
    factor_values = X[:, factor_idx]
    ic_pearson, p_pearson = pearsonr(factor_values, y)
    ic_spearman, p_spearman = spearmanr(factor_values, y)
    lr = LinearRegression()
    lr.fit(factor_values.reshape(-1, 1), y)
    coef = lr.coef_[0]
    r2 = lr.score(factor_values.reshape(-1, 1), y)
    return {
        'factor': factor_name,
        'ic_pearson': ic_pearson,
        'ic_spearman': ic_spearman,
        'p_pearson': p_pearson,
        'p_spearman': p_spearman,
        'coef': coef,
        'r2': r2,
        'abs_coef': abs(coef)
    }

def select_top_factors(df, factor_cols, y, top_n=50):
    """
    筛选Top因子
    """
    X = df[factor_cols].values
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_winsorized = winsorize_data(X_scaled)
    
    # 评估所有因子
    factor_results = []
    for i, factor_name in enumerate(factor_cols):
        try:
            result = evaluate_single_factor(X_winsorized, y, factor_name, i)
            factor_results.append(result)
        except:
            pass
    
    factor_df = pd.DataFrame(factor_results)
    factor_df = factor_df.sort_values('abs_coef', ascending=False)
    
    # 筛选
    selected = factor_df[
        (factor_df['abs_coef'] > 0.02) & (factor_df['p_pearson'] < 0.1)
    ].copy()
    
    if len(selected) < 10:
        selected = factor_df.head(30).copy()
    
    top_factors = selected.head(top_n)
    top_factor_names = top_factors['factor'].tolist()
    
    print(f"筛选后因子数: {len(top_factors)}")
    return top_factor_names, factor_df, X_winsorized