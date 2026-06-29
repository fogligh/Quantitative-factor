# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 复合因子构建
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

def build_composite_factors(df, top_factor_names, y, factor_cols, X_winsorized, 
                            evaluate_single_factor_func):
    """
    构建10个复合因子
    """
    X = df[top_factor_names].values
    scaler_comp = StandardScaler()
    X_comp = scaler_comp.fit_transform(X)
    
    # 计算IC权重
    factor_weights = []
    for name in top_factor_names:
        idx = factor_cols.index(name)
        weight = evaluate_single_factor_func(X_winsorized, y, name, idx)['abs_coef']
        factor_weights.append(weight)
    factor_weights = np.array(factor_weights)
    if factor_weights.sum() > 0:
        factor_weights = factor_weights / factor_weights.sum()
    else:
        factor_weights = np.ones(len(top_factor_names)) / len(top_factor_names)
    
    composite_factors = {}
    
    # 1. 等权
    composite_factors['Equal_Weight'] = X_comp.mean(axis=1)
    
    # 2. IC加权
    composite_factors['IC_Weighted'] = X_comp @ factor_weights
    
    # 3. PCA第一主成分
    pca = PCA(n_components=min(10, X_comp.shape[1]))
    pca_result = pca.fit_transform(X_comp)
    composite_factors['PCA_1'] = pca_result[:, 0]
    if X_comp.shape[1] > 1:
        composite_factors['PCA_2'] = pca_result[:, 1]
    
    # 4. Lasso加权
    lasso = Lasso(alpha=0.01, max_iter=10000)
    lasso.fit(X_comp, y)
    lasso_weights = np.abs(lasso.coef_)
    if lasso_weights.sum() > 0:
        lasso_weights = lasso_weights / lasso_weights.sum()
        composite_factors['Lasso_Weighted'] = X_comp @ lasso_weights
    
    # 5. Ridge加权
    ridge = Ridge(alpha=0.1)
    ridge.fit(X_comp, y)
    ridge_weights = np.abs(ridge.coef_)
    if ridge_weights.sum() > 0:
        ridge_weights = ridge_weights / ridge_weights.sum()
        composite_factors['Ridge_Weighted'] = X_comp @ ridge_weights
    
    # 6. ElasticNet加权
    elastic = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)
    elastic.fit(X_comp, y)
    elastic_weights = np.abs(elastic.coef_)
    if elastic_weights.sum() > 0:
        elastic_weights = elastic_weights / elastic_weights.sum()
        composite_factors['ElasticNet_Weighted'] = X_comp @ elastic_weights
    
    # 7. 动量
    if len(X_comp) > 10:
        momentum = np.zeros(len(X_comp))
        for i in range(10, len(X_comp)):
            momentum[i] = X_comp[i].mean() - X_comp[i-10].mean()
        composite_factors['Momentum'] = momentum
    
    # 8. 质量加权
    std_inv = 1 / (X_comp.std(axis=0) + 1e-10)
    std_weights = std_inv / std_inv.sum()
    composite_factors['Quality'] = X_comp @ std_weights
    
    # 9. 综合得分
    all_factors = [f for f in composite_factors.values()]
    if all_factors:
        all_array = np.array(all_factors)
        composite_factors['Composite_Score'] = all_array.mean(axis=0)
    
    print(f"构建复合因子数: {len(composite_factors)}")
    return composite_factors

def evaluate_composite_factors(composite_factors, y):
    """评估复合因子"""
    comp_results = []
    for name, factor in composite_factors.items():
        lr = LinearRegression()
        lr.fit(factor.reshape(-1, 1), y)
        ic, p = pearsonr(factor, y)
        comp_results.append({
            'factor': name, 
            'ic': ic, 
            'p_value': p, 
            'r2': lr.score(factor.reshape(-1, 1), y)
        })
    comp_df = pd.DataFrame(comp_results).sort_values('ic', ascending=False)
    return comp_df