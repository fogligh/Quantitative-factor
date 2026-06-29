# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 可视化
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

def plot_cumulative_returns(backtest_results, y_train, y_test, output_dir):
    """绘制累计收益曲线（随机森林与其他模型分开）"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 分离随机森林和其他模型
    rf_results = [r for r in backtest_results if r['model'] == 'RandomForest']
    other_results = [r for r in backtest_results if r['model'] != 'RandomForest']
    
    # 行0: 训练集，行1: 测试集
    # 列0: 其他模型，列1: 随机森林
    periods = [('train', y_train), ('test', y_test)]
    
    for row, (period, y_data) in enumerate(periods):
        # 左列：其他模型
        ax_left = axes[row, 0]
        for result in other_results:
            if period == 'train':
                strategy_returns = result['train_strategy_returns']
            else:
                strategy_returns = result['test_strategy_returns']
            
            strategy_returns = pd.Series(strategy_returns).replace([np.inf, -np.inf], 0).fillna(0)
            strategy_returns = strategy_returns.clip(-0.03, 0.03)
            
            if len(strategy_returns) > 0:
                cumulative = (1 + strategy_returns).cumprod()
                ax_left.plot(cumulative, label=result['model'], linewidth=1.5, alpha=0.7)
        
        # 买入持有基准（左列）
        y_clean = pd.Series(y_data).replace([np.inf, -np.inf], 0).fillna(0)
        y_clean = y_clean.clip(-0.03, 0.03)
        if len(y_clean) > 0:
            buy_hold = (1 + y_clean).cumprod()
            ax_left.plot(buy_hold, 'k--', label='Buy & Hold', linewidth=2)
        
        ax_left.set_xlabel('Time', fontsize=11)
        ax_left.set_ylabel('Cumulative Return', fontsize=11)
        ax_left.set_title(f'{period} - Linear Models', fontsize=12, fontweight='bold')
        ax_left.legend(loc='upper left', fontsize=8)
        ax_left.grid(True, alpha=0.3)
        
        # 右列：随机森林
        ax_right = axes[row, 1]
        for result in rf_results:
            if period == 'train':
                strategy_returns = result['train_strategy_returns']
            else:
                strategy_returns = result['test_strategy_returns']
            
            strategy_returns = pd.Series(strategy_returns).replace([np.inf, -np.inf], 0).fillna(0)
            strategy_returns = strategy_returns.clip(-0.03, 0.03)
            
            if len(strategy_returns) > 0:
                cumulative = (1 + strategy_returns).cumprod()
                ax_right.plot(cumulative, label=result['model'], linewidth=2, color='red')
        
        # 买入持有基准（右列）
        if len(y_clean) > 0:
            buy_hold = (1 + y_clean).cumprod()
            ax_right.plot(buy_hold, 'k--', label='Buy & Hold', linewidth=2)
        
        ax_right.set_xlabel('Time', fontsize=11)
        ax_right.set_ylabel('Cumulative Return', fontsize=11)
        ax_right.set_title(f'{period} - RandomForest', fontsize=12, fontweight='bold')
        ax_right.legend(loc='upper left', fontsize=8)
        ax_right.grid(True, alpha=0.3)
    
    plt.suptitle('Strategy Cumulative Returns Comparison (Separate Views)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_累计收益曲线图.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== 额外：绘制所有模型在同一张图（使用对数坐标） =====
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, (ax, period, y_data) in enumerate([
        (axes2[0], 'train', y_train),
        (axes2[1], 'test', y_test)
    ]):
        for result in backtest_results:
            if period == 'train':
                strategy_returns = result['train_strategy_returns']
            else:
                strategy_returns = result['test_strategy_returns']
            
            strategy_returns = pd.Series(strategy_returns).replace([np.inf, -np.inf], 0).fillna(0)
            strategy_returns = strategy_returns.clip(-0.03, 0.03)
            
            if len(strategy_returns) > 0:
                cumulative = (1 + strategy_returns).cumprod()
                # 转换为百分比
                cumulative_pct = (cumulative - 1) * 100
                ax.plot(cumulative_pct, label=result['model'], linewidth=1.5, alpha=0.7)
        
        y_clean = pd.Series(y_data).replace([np.inf, -np.inf], 0).fillna(0)
        y_clean = y_clean.clip(-0.03, 0.03)
        if len(y_clean) > 0:
            buy_hold = (1 + y_clean).cumprod()
            buy_hold_pct = (buy_hold - 1) * 100
            ax.plot(buy_hold_pct, 'k--', label='Buy & Hold', linewidth=2)
        
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Cumulative Return (%)', fontsize=12)
        ax.set_title(f'{period} Cumulative Returns (%)', fontsize=13, fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('All Models Cumulative Returns (%)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1b_累计收益曲线_百分比.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    
def plot_performance_metrics(backtest_df, output_dir):
    """绘制绩效指标对比"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    model_names = backtest_df['model'].tolist()
    x = np.arange(len(model_names))
    width = 0.35
    
    # 年化收益
    ax1 = axes[0]
    test_annual = backtest_df['test_annual_return'].fillna(0).tolist()
    train_annual = backtest_df['train_annual_return'].fillna(0).tolist()
    buy_hold = backtest_df['buy_hold_return'].iloc[0] if not pd.isna(backtest_df['buy_hold_return'].iloc[0]) else 0
    ax1.bar(x - width/2, train_annual, width, label='Train', color='steelblue', alpha=0.7)
    ax1.bar(x + width/2, test_annual, width, label='Test', color='orange', alpha=0.7)
    ax1.axhline(y=buy_hold, color='red', linestyle='--', linewidth=2, label=f'Buy&Hold: {buy_hold:.2%}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.set_ylabel('Annual Return', fontsize=12)
    ax1.set_title('Annual Return Comparison', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 夏普比率
    ax2 = axes[1]
    test_sharpe = backtest_df['test_sharpe'].fillna(0).tolist()
    train_sharpe = backtest_df['train_sharpe'].fillna(0).tolist()
    ax2.bar(x - width/2, train_sharpe, width, label='Train', color='steelblue', alpha=0.7)
    ax2.bar(x + width/2, test_sharpe, width, label='Test', color='orange', alpha=0.7)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.set_ylabel('Sharpe Ratio', fontsize=12)
    ax2.set_title('Sharpe Ratio Comparison', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 最大回撤
    ax3 = axes[2]
    test_dd = backtest_df['test_max_drawdown'].fillna(0).tolist()
    train_dd = backtest_df['train_max_drawdown'].fillna(0).tolist()
    ax3.bar(x - width/2, train_dd, width, label='Train', color='steelblue', alpha=0.7)
    ax3.bar(x + width/2, test_dd, width, label='Test', color='orange', alpha=0.7)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=45, ha='right')
    ax3.set_ylabel('Max Drawdown', fontsize=12)
    ax3.set_title('Max Drawdown Comparison', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Backtest Performance Metrics Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_绩效指标对比图.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_drawdown(best_result, best_model_name, y_train, y_test, output_dir):
    """绘制最佳模型回撤曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, (ax, period) in enumerate([
        (axes[0], 'train'),
        (axes[1], 'test')
    ]):
        if period == 'train':
            strategy_returns = best_result['train_strategy_returns']
        else:
            strategy_returns = best_result['test_strategy_returns']
        
        strategy_returns = pd.Series(strategy_returns).replace([np.inf, -np.inf], 0).fillna(0)
        strategy_returns = strategy_returns.clip(-0.03, 0.03)
        
        if len(strategy_returns) > 0:
            cumulative = (1 + strategy_returns).cumprod()
            cumulative_max = cumulative.expanding().max()
            drawdown = (cumulative - cumulative_max) / cumulative_max
            
            ax.fill_between(range(len(drawdown)), 0, drawdown, color='red', alpha=0.5)
            ax.plot(drawdown, color='darkred', linewidth=1.5)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.set_xlabel('Time', fontsize=12)
            ax.set_ylabel('Drawdown', fontsize=12)
            ax.set_title(f'{best_model_name} - {period} Drawdown\nMax DD: {drawdown.min():.2%}', 
                         fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Best Model ({best_model_name}) Drawdown Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_最佳模型回撤曲线图.png'), dpi=300, bbox_inches='tight')
    plt.close()