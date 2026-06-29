# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 模型训练与回测
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def calculate_returns_from_pred(predictions, actual_returns, threshold=0.001):
    """基于预测值计算策略收益"""
    signal = np.zeros_like(predictions)
    signal[predictions > threshold] = 1
    signal[predictions < -threshold] = -1
    
    strategy_returns = signal * actual_returns
    strategy_returns = pd.Series(strategy_returns)
    strategy_returns = strategy_returns.replace([np.inf, -np.inf], 0)
    strategy_returns = strategy_returns.fillna(0)
    strategy_returns = strategy_returns.clip(-0.03, 0.03)
    
    return strategy_returns.values

def calculate_performance_metrics(returns, annual_factor=252, max_annual_return=5):
    """计算绩效指标"""
    returns = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(returns) < 10:
        return {'年化收益率': 0, '夏普比率': 0, '最大回撤': 0, '累计收益': 0, 
                '年化波动率': 0, '胜率': 0, '盈亏比': 0}
    
    # 截断极端值
    returns = returns.clip(-0.05, 0.05)
    mean, std = returns.mean(), returns.std()
    if std > 0:
        returns = returns.clip(mean - 3*std, mean + 3*std)
    
    # 累计收益
    cumulative = (1 + returns).cumprod()
    total_return = cumulative.iloc[-1] - 1
    total_return = np.clip(total_return, -0.99, 10)
    
    # 年化收益率
    n = len(returns)
    if n > 0 and total_return > -1:
        annual_return = (1 + total_return) ** (annual_factor / n) - 1
    else:
        annual_return = 0
    annual_return = np.clip(annual_return, -max_annual_return, max_annual_return)
    
    # 年化波动率
    annual_volatility = returns.std() * np.sqrt(annual_factor)
    
    # 夏普比率
    sharpe = annual_return / annual_volatility if annual_volatility > 0 else 0
    sharpe = np.clip(sharpe, -10, 10)
    
    # 最大回撤
    cumulative_max = cumulative.expanding().max()
    drawdown = (cumulative - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min() if len(drawdown) > 0 else 0
    max_drawdown = max(-1, max_drawdown)
    
    # 胜率
    win_rate = (returns > 0).sum() / len(returns) if len(returns) > 0 else 0
    
    # 盈亏比
    pos, neg = returns[returns > 0], returns[returns < 0]
    avg_win = pos.mean() if len(pos) > 0 else 0
    avg_loss = abs(neg.mean()) if len(neg) > 0 else 0
    profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0
    
    return {
        '年化收益率': annual_return,
        '累计收益': total_return,
        '年化波动率': annual_volatility,
        '夏普比率': sharpe,
        '最大回撤': max_drawdown,
        '胜率': win_rate,
        '盈亏比': profit_loss_ratio
    }

def get_models():
    """获取模型字典"""
    return {
        'OLS': LinearRegression(),
        'Ridge': Ridge(alpha=0.1, random_state=42),
        'Lasso': Lasso(alpha=0.01, max_iter=10000, random_state=42),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=42),
        'RandomForest': RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
    }

def run_backtest(X_final_scaled, y, train_ratio=0.7):
    """
    运行回测
    """
    train_size = int(len(X_final_scaled) * train_ratio)
    X_train = X_final_scaled[:train_size]
    X_test = X_final_scaled[train_size:]
    y_train = y[:train_size]
    y_test = y[train_size:]
    
    print(f"训练集: {len(y_train)}, 测试集: {len(y_test)}")
    
    models = get_models()
    backtest_results = []
    
    for name, model in models.items():
        print(f"训练模型: {name}")
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        # 策略收益
        train_strategy = calculate_returns_from_pred(y_train_pred, y_train)
        test_strategy = calculate_returns_from_pred(y_test_pred, y_test)
        
        train_strategy = pd.Series(train_strategy).replace([np.inf, -np.inf], 0).fillna(0).values
        test_strategy = pd.Series(test_strategy).replace([np.inf, -np.inf], 0).fillna(0).values
        
        train_metrics = calculate_performance_metrics(train_strategy)
        test_metrics = calculate_performance_metrics(test_strategy)
        bh_metrics = calculate_performance_metrics(y_test)
        
        backtest_results.append({
            'model': name,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_annual_return': train_metrics['年化收益率'],
            'test_annual_return': test_metrics['年化收益率'],
            'train_sharpe': train_metrics['夏普比率'],
            'test_sharpe': test_metrics['夏普比率'],
            'train_max_drawdown': train_metrics['最大回撤'],
            'test_max_drawdown': test_metrics['最大回撤'],
            'train_win_rate': train_metrics['胜率'],
            'test_win_rate': test_metrics['胜率'],
            'test_volatility': test_metrics['年化波动率'],
            'train_cumulative': train_metrics['累计收益'],
            'test_cumulative': test_metrics['累计收益'],
            'buy_hold_return': bh_metrics['年化收益率'],
            'train_strategy_returns': train_strategy,
            'test_strategy_returns': test_strategy,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred
        })
    
    backtest_df = pd.DataFrame(backtest_results)
    return backtest_df, y_train, y_test, models ,backtest_results