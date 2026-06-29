# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 数据加载与预处理
"""

import pandas as pd
import numpy as np
import os
import re
import warnings
warnings.filterwarnings('ignore')

def load_stock_data(data_path=None):
    """
    加载股票数据
    """
    if data_path is None:
        current_dir = os.getcwd()
        data_path = os.path.join(current_dir, '../../stocks_data_with_info.csv')
        
        
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    print(f"数据加载成功，形状: {df.shape}")
    return df

def preprocess_data(df):
    """
    数据预处理
    """
    df = df.copy()
    
    # 日期处理
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_cols:
        date_col = date_cols[0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        has_date = True
    else:
        has_date = False
        date_col = None
    
    # 识别数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    return df, numeric_cols, has_date, date_col

def prepare_factors(df, numeric_cols, date_col=None):
    """
    准备因子数据
    """
    exclude_cols = []
    if date_col:
        exclude_cols.append(date_col)
    
    # 目标变量
    target_cols = [col for col in numeric_cols if 'return' in col.lower() or 'close' in col.lower()]
    if target_cols:
        target_col = target_cols[0]
    else:
        target_col = numeric_cols[-1]
    print(f"目标变量: {target_col}")
    
    # 计算收益率
    if 'return' not in df.columns:
        df['return'] = df[target_col].pct_change()
        df['return'] = df['return'].replace([np.inf, -np.inf], np.nan)
        df['return'] = df['return'].clip(-0.2, 0.2)
        df = df.dropna(subset=['return'])
    else:
        df['return'] = df['return']
    
    # 因子列
    factor_cols = [col for col in numeric_cols if col not in exclude_cols and col != target_col and col != 'return']
    print(f"因子池大小: {len(factor_cols)}")
    
    return df, factor_cols, target_col