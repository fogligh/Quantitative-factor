# -*- coding: utf-8 -*-
"""
多因子量化选股框架 - 主程序
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 获取当前代码所在目录
# ============================================================================

# try:
#     current_dir = os.path.dirname(os.path.abspath(__file__))
# except NameError:
#     current_dir = os.getcwd()
#     print("警告: 在Jupyter环境中运行，使用当前工作目录")

try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_dir = os.getcwd()

os.chdir(current_dir)
print(f"当前代码目录: {current_dir}")

# 导入各模块
from data_loader import load_stock_data, preprocess_data, prepare_factors
from factor_evaluator import select_top_factors, evaluate_single_factor
from composite_builder import build_composite_factors, evaluate_composite_factors
from backtest_engine import run_backtest, get_models
from rolling_validator import rolling_validation, expanding_validation
from visualizer import plot_cumulative_returns, plot_performance_metrics, plot_drawdown

def main():
    print("="*80)
    print("多因子量化选股框架 - 完整流程")
    print("="*80 + "\n")
    
    # 1. 加载数据
    print("步骤1: 加载数据...")
    df = load_stock_data()
    df, numeric_cols, has_date, date_col = preprocess_data(df)
    df, factor_cols, target_col = prepare_factors(df, numeric_cols, date_col)
    
    # 2. 准备数据
    print("\n步骤2: 准备因子数据...")
    X = df[factor_cols].values
    y = df['return'].values
    
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. 因子筛选
    print("\n步骤3: 因子评估与筛选...")
    top_factor_names, factor_df, X_winsorized = select_top_factors(df, factor_cols, y)
    
    # 4. 构建复合因子
    print("\n步骤4: 构建复合因子...")
    composite_factors = build_composite_factors(
        df, top_factor_names, y, factor_cols, X_winsorized, evaluate_single_factor
    )
    comp_df = evaluate_composite_factors(composite_factors, y)
    print("\n复合因子IC排名:")
    print(comp_df.head(10))
    
    # 5. 选择最佳复合因子
    print("\n步骤5: 选择最佳复合因子...")
    best_composites = comp_df[comp_df['p_value'] < 0.05].head(8)
    if len(best_composites) < 3:
        best_composites = comp_df.head(8)
    best_comp_names = best_composites['factor'].tolist()
    print(f"选取复合因子: {best_comp_names}")
    
    # 6. 构建最终模型
    X_final = np.column_stack([composite_factors[name] for name in best_comp_names])
    scaler_final = StandardScaler()
    X_final_scaled = scaler_final.fit_transform(X_final)
    
    # 7. 运行回测
    print("\n步骤6: 运行回测...")
    backtest_df, y_train, y_test, models ,backtest_results= run_backtest(X_final_scaled, y)
    
    # 8. 滚动验证
    print("\n步骤7: 滚动验证...")
    rolling_results = rolling_validation(X_final_scaled, y, window_size=60, step=20)
    print(f"滚动验证完成，共{len(rolling_results)}个窗口")
    print(f"平均R²: {rolling_results['r2'].mean():.4f}")
    
    # 9. 输出结果
    print("\n" + "="*80)
    print("回测结果汇总")
    print("="*80)
    print("\n【训练集】")
    print(backtest_df[['model', 'train_r2', 'train_annual_return', 'train_sharpe', 
                       'train_max_drawdown', 'train_win_rate']].to_string(index=False))
    print("\n【测试集】")
    print(backtest_df[['model', 'test_r2', 'test_annual_return', 'test_sharpe', 
                       'test_max_drawdown', 'test_win_rate', 'buy_hold_return']].to_string(index=False))
    
    # 10. 最佳模型
    best_idx = backtest_df['test_sharpe'].idxmax()
    best_model_name = backtest_df.loc[best_idx, 'model']
    best_result = backtest_df.loc[best_idx]
    print(f"\n最佳模型: {best_model_name}")
    print(f"  测试集年化收益: {best_result['test_annual_return']:.2%}")
    print(f"  测试集夏普比率: {best_result['test_sharpe']:.4f}")
    print(f"  测试集最大回撤: {best_result['test_max_drawdown']:.2%}")
    
    # ===== 11. 生成可视化图表（新增） =====
    print("\n步骤8: 生成可视化图表...")
    output_dir = os.path.join(current_dir, '多因子模型回测结果')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 图1：累计收益曲线
    try:
        plot_cumulative_returns(backtest_results, y_train, y_test, output_dir)
        print("图1已保存: 累计收益曲线图")
    except Exception as e:
        print(f"图1生成失败: {e}")
    
    # 图2：绩效指标对比
    try:
        plot_performance_metrics(backtest_df, output_dir)
        print("图2已保存: 绩效指标对比图")
    except Exception as e:
        print(f"图2生成失败: {e}")
    
    # 图3：最佳模型回撤曲线
    try:
        plot_drawdown(best_result, best_model_name, y_train, y_test, output_dir)
        print("图3已保存: 最佳模型回撤曲线图")
    except Exception as e:
        print(f"图3生成失败: {e}")
    
    # 11. 生成报告
    print("\n步骤8: 生成报告...")
    output_dir = os.path.join(current_dir, '多因子模型回测结果')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 生成报告文本
    report_path = os.path.join(output_dir, '多因子模型回测报告.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("多因子模型回测报告\n")
        f.write("="*80 + "\n\n")
        f.write(f"数据形状: {df.shape}\n")
        f.write(f"因子池大小: {len(factor_cols)}\n")
        f.write(f"有效因子数: {len(top_factor_names)}\n")
        f.write(f"复合因子数: {len(composite_factors)}\n\n")
        f.write("模型表现:\n")
        f.write(backtest_df.to_string(index=False))
        f.write(f"\n\n最佳模型: {best_model_name}\n")
        f.write(f"测试集R²: {best_result['test_r2']:.4f}\n")
        f.write(f"测试集年化收益: {best_result['test_annual_return']:.2%}\n")
        f.write(f"测试集夏普比率: {best_result['test_sharpe']:.4f}\n")
        f.write(f"测试集最大回撤: {best_result['test_max_drawdown']:.2%}\n")
        f.write("\n报告生成时间: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("="*80 + "\n")
    
    print(f"报告已生成: {report_path}")
    print("\n" + "="*80)
    print("分析完成！")

if __name__ == "__main__":
    main()