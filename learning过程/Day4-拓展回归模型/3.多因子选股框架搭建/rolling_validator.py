# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 滚动验证
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

def rolling_validation(X_scaled, y, window_size=60, step=20):
    """
    滚动窗口验证
    window_size: 训练窗口大小
    step: 步长
    """
    n = len(X_scaled)
    results = []
    
    for start in range(0, n - window_size, step):
        train_end = start + window_size
        test_end = min(train_end + step, n)
        
        if test_end - train_end < 5:
            break
        
        X_train = X_scaled[start:train_end]
        y_train = y[start:train_end]
        X_test = X_scaled[train_end:test_end]
        y_test = y[train_end:test_end]
        
        # 简单线性回归作为基准
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            'start': start,
            'train_end': train_end,
            'test_end': test_end,
            'r2': r2,
            'train_size': len(X_train),
            'test_size': len(X_test)
        })
    
    return pd.DataFrame(results)

def expanding_validation(X_scaled, y, min_window=60, step=20):
    """
    扩展窗口验证
    """
    n = len(X_scaled)
    results = []
    
    for train_end in range(min_window, n - step, step):
        test_end = min(train_end + step, n)
        
        if test_end - train_end < 5:
            break
        
        X_train = X_scaled[:train_end]
        y_train = y[:train_end]
        X_test = X_scaled[train_end:test_end]
        y_test = y[train_end:test_end]
        
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            'train_end': train_end,
            'test_end': test_end,
            'r2': r2,
            'train_size': len(X_train),
            'test_size': len(X_test)
        })
    
    return pd.DataFrame(results)