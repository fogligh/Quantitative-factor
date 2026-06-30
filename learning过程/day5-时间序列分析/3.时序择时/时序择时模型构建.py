import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
from scipy.optimize import minimize
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置英文字体支持
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False

sns.set_style('whitegrid')
sns.set_palette('husl')

# ============================================================================
# 设置工作目录
# ============================================================================
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_dir = os.getcwd()

os.chdir(current_dir)
print(f"当前代码目录: {current_dir}")

print("=" * 80)
print("时序择时小模型 - 基于波动率的仓位管理")
print("=" * 80)

# ============================================================================
# 模块1: 数据加载与预处理
# ============================================================================
class DataLoader:
    """数据加载与预处理模块"""
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.stock_data = {}
        self.symbols = []
        
    def load_data(self):
        """加载数据"""
        print("\n[DataLoader] 加载数据...")
        
        # 检查文件是否存在
        if not os.path.exists(self.file_path):
            print(f"  警告: 文件不存在 {self.file_path}")
            print(f"  尝试查找上级目录...")
            parent_dir = os.path.dirname(os.getcwd())
            test_path = os.path.join(parent_dir, self.file_path)
            if os.path.exists(test_path):
                self.file_path = test_path
                print(f"  找到文件: {self.file_path}")
            else:
                test_path = os.path.join(os.getcwd(), self.file_path)
                if os.path.exists(test_path):
                    self.file_path = test_path
                    print(f"  找到文件: {self.file_path}")
                else:
                    raise FileNotFoundError(f"无法找到数据文件: {self.file_path}")
        
        self.df = pd.read_csv(self.file_path)
        print(f"  数据形状: {self.df.shape}")
        return self.df
    
    def preprocess(self):
        """数据预处理"""
        print("\n[DataLoader] 数据预处理...")
        
        if 'trade_date' in self.df.columns:
            self.df['trade_date'] = pd.to_datetime(self.df['trade_date'])
            self.df = self.df.sort_values(['ts_code', 'trade_date'])
            print(f"  日期列处理完成")
        
        if 'ts_code' in self.df.columns:
            self.symbols = self.df['ts_code'].unique()
            print(f"  股票数量: {len(self.symbols)}")
        
        for symbol in self.symbols:
            stock_df = self.df[self.df['ts_code'] == symbol].copy()
            stock_df = stock_df.sort_values('trade_date')
            stock_df.set_index('trade_date', inplace=True)
            self.stock_data[symbol] = stock_df['close']
        
        return self.stock_data
    
    def get_stock_data(self, symbol, start_date=None, end_date=None):
        """获取单只股票数据"""
        data = self.stock_data.get(symbol)
        if data is not None:
            if start_date:
                data = data.loc[start_date:]
            if end_date:
                data = data.loc[:end_date]
        return data
    
    def get_returns(self, symbol, start_date=None, end_date=None):
        """获取收益率"""
        price = self.get_stock_data(symbol, start_date, end_date)
        if price is not None and len(price) > 1:
            returns = price.pct_change().dropna()
            return returns
        return None

# ============================================================================
# 模块2: 波动率计算
# ============================================================================
class VolatilityCalculator:
    """波动率计算模块"""
    
    def __init__(self):
        self.volatility_methods = {}
    
    def calculate_historical_volatility(self, returns, window=20):
        """计算历史波动率（滚动标准差）"""
        if len(returns) < window:
            return pd.Series(index=returns.index, dtype=float)
        return returns.rolling(window=window).std() * np.sqrt(252)
    
    def calculate_ewma_volatility(self, returns, lambda_=0.94):
        """计算EWMA波动率"""
        if len(returns) < 2:
            return np.nan
        weights = (1 - lambda_) * lambda_**np.arange(len(returns))[::-1]
        weights = weights / weights.sum()
        ewma_var = np.sum(weights * returns**2)
        return np.sqrt(ewma_var * 252)
    
    def calculate_garch_volatility(self, returns):
        """计算GARCH(1,1)波动率"""
        if len(returns) < 10:
            return np.full(len(returns), np.nan)
        
        n = len(returns)
        params = self._fit_garch11(returns)
        omega, alpha, beta = params
        
        sigma2 = np.var(returns)
        sigma2_t = np.zeros(n)
        sigma2_t[0] = sigma2
        
        for t in range(1, n):
            sigma2_t[t] = omega + alpha * returns.iloc[t-1]**2 + beta * sigma2_t[t-1]
        
        return np.sqrt(sigma2_t) * np.sqrt(252)
    
    def _fit_garch11(self, returns):
        """拟合GARCH(1,1)参数"""
        def neg_log_likelihood(params):
            omega, alpha, beta = params
            n = len(returns)
            sigma2 = np.var(returns)
            sigma2_t = np.zeros(n)
            sigma2_t[0] = sigma2
            
            for t in range(1, n):
                sigma2_t[t] = omega + alpha * returns.iloc[t-1]**2 + beta * sigma2_t[t-1]
            
            ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2_t) + returns**2 / sigma2_t)
            return -ll
        
        initial_params = [0.01, 0.05, 0.90]
        bounds = [(1e-6, 1), (1e-6, 1), (1e-6, 1)]
        constraints = {'type': 'ineq', 'fun': lambda x: 1 - x[1] - x[2]}
        
        try:
            result = minimize(neg_log_likelihood, initial_params, 
                             method='SLSQP', bounds=bounds, constraints=constraints)
            return result.x
        except:
            return [0.01, 0.05, 0.90]
    
    def get_volatility_forecast(self, returns, method='ewma', window=20):
        """获取波动率预测"""
        if returns is None or len(returns) < 10:
            return np.nan
        
        if method == 'historical':
            vol = self.calculate_historical_volatility(returns, window)
            return vol.iloc[-1] if len(vol) > 0 else np.nan
        elif method == 'ewma':
            return self.calculate_ewma_volatility(returns)
        elif method == 'garch':
            vol_series = self.calculate_garch_volatility(returns)
            return vol_series[-1] if len(vol_series) > 0 else np.nan
        else:
            raise ValueError(f"不支持的波动率方法: {method}")

# ============================================================================
# 模块3: 趋势判断
# ============================================================================
class TrendDetector:
    """趋势判断模块"""
    
    def __init__(self):
        pass
    
    def calculate_momentum(self, price, period=20):
        """计算动量"""
        if len(price) < period:
            return pd.Series(index=price.index, dtype=float)
        return (price - price.shift(period)) / price.shift(period) * 100
    
    def calculate_moving_average(self, price, window=20):
        """计算移动平均"""
        if len(price) < window:
            return pd.Series(index=price.index, dtype=float)
        return price.rolling(window=window).mean()
    
    def detect_trend(self, price, method='ma', window=20):
        """判断趋势方向"""
        if len(price) < window:
            return 0
        
        if method == 'ma':
            ma = self.calculate_moving_average(price, window)
            if len(ma) > 0 and pd.notnull(ma.iloc[-1]):
                last_price = price.iloc[-1]
                last_ma = ma.iloc[-1]
                if last_price > last_ma * 1.02:
                    return 1
                elif last_price < last_ma * 0.98:
                    return -1
                else:
                    return 0
        return 0

# ============================================================================
# 模块4: 仓位管理
# ============================================================================
class PositionManager:
    """仓位管理模块"""
    
    def __init__(self, max_position=1.0, min_position=0.0):
        self.max_position = max_position
        self.min_position = min_position
    
    def calculate_position_by_volatility(self, volatility, vol_threshold_low=0.15, 
                                        vol_threshold_high=0.35):
        """基于波动率计算仓位"""
        if pd.isnull(volatility) or volatility <= 0:
            return 0.5  # 默认中等仓位
        
        if volatility <= vol_threshold_low:
            position = self.max_position
        elif volatility >= vol_threshold_high:
            position = self.min_position
        else:
            ratio = (volatility - vol_threshold_low) / (vol_threshold_high - vol_threshold_low)
            position = self.max_position * (1 - ratio)
        
        return np.clip(position, self.min_position, self.max_position)
    
    def calculate_position_combined(self, volatility, trend_signal, 
                                   vol_threshold_low=0.15, vol_threshold_high=0.35,
                                   trend_boost=0.2):
        """综合波动率和趋势信号的仓位计算"""
        if pd.isnull(volatility) or volatility <= 0:
            return 0.5
        
        base_position = self.calculate_position_by_volatility(
            volatility, vol_threshold_low, vol_threshold_high
        )
        
        if trend_signal == 1:
            position = base_position * (1 + trend_boost)
        elif trend_signal == -1:
            position = base_position * (1 - trend_boost)
        else:
            position = base_position
        
        return np.clip(position, self.min_position, self.max_position)

# ============================================================================
# 模块5: 择时策略
# ============================================================================
class TimingStrategy:
    """择时策略主模块"""
    
    def __init__(self, symbol, data_loader, vol_calculator, trend_detector, position_manager):
        self.symbol = symbol
        self.data_loader = data_loader
        self.vol_calculator = vol_calculator
        self.trend_detector = trend_detector
        self.position_manager = position_manager
        
        self.price_data = None
        self.returns_data = None
        self.signals = None
        self.positions = None
        
    def prepare_data(self, start_date=None, end_date=None):
        """准备数据"""
        self.price_data = self.data_loader.get_stock_data(self.symbol, start_date, end_date)
        self.returns_data = self.data_loader.get_returns(self.symbol, start_date, end_date)
        
        if self.price_data is None or len(self.price_data) < 50:
            print(f"\n[TimingStrategy] 警告: {self.symbol} 数据不足")
            return None, None
        
        print(f"\n[TimingStrategy] 数据准备完成: {len(self.price_data)}个交易日")
        return self.price_data, self.returns_data
    
    def generate_signals(self, vol_method='ewma', window=20, 
                        vol_threshold_low=0.15, vol_threshold_high=0.35):
        """生成交易信号"""
        if self.price_data is None or self.returns_data is None:
            print(f"\n[TimingStrategy] 错误: 数据未准备")
            return None
        
        print(f"\n[TimingStrategy] 生成交易信号...")
        
        signals = pd.DataFrame(index=self.price_data.index)
        
        # 1. 计算波动率（滚动计算）
        signals['volatility'] = np.nan
        vol_series = self.vol_calculator.calculate_historical_volatility(
            self.returns_data, window=window
        )
        if len(vol_series) > 0:
            # 使用滚动波动率，并填充缺失值
            signals['volatility'] = vol_series
        
        # 对于缺失值，使用前向填充
        signals['volatility'] = signals['volatility'].fillna(method='ffill')
        signals['volatility'] = signals['volatility'].fillna(0.2)  # 默认波动率
        
        # 2. 计算趋势信号
        signals['trend_ma'] = self.trend_detector.detect_trend(
            self.price_data, method='ma', window=20
        )
        
        # 3. 计算动量
        signals['momentum_20d'] = self.trend_detector.calculate_momentum(
            self.price_data, period=20
        )
        signals['momentum_20d'] = signals['momentum_20d'].fillna(0)
        
        # 4. 计算移动平均线
        signals['ma_20'] = self.trend_detector.calculate_moving_average(
            self.price_data, window=20
        )
        signals['ma_60'] = self.trend_detector.calculate_moving_average(
            self.price_data, window=60
        )
        signals['ma_20'] = signals['ma_20'].fillna(method='ffill')
        signals['ma_60'] = signals['ma_60'].fillna(method='ffill')
        signals['ma_cross'] = np.where(
            signals['ma_20'] > signals['ma_60'], 1, -1
        )
        
        # 5. 计算仓位
        signals['position_vol'] = signals['volatility'].apply(
            lambda x: self.position_manager.calculate_position_by_volatility(
                x, vol_threshold_low, vol_threshold_high
            )
        )
        
        signals['position_combined'] = signals.apply(
            lambda row: self.position_manager.calculate_position_combined(
                row['volatility'],
                row['trend_ma'],
                vol_threshold_low, vol_threshold_high
            ),
            axis=1
        )
        
        # 6. 生成交易信号
        signals['signal'] = 0
        signals.loc[signals['position_combined'] > 0.7, 'signal'] = 1
        signals.loc[signals['position_combined'] < 0.3, 'signal'] = -1
        
        # 7. 计算收益
        signals['returns'] = self.returns_data
        signals['strategy_returns'] = signals['position_combined'].shift(1) * signals['returns']
        signals['strategy_returns'] = signals['strategy_returns'].fillna(0)
        signals['cumulative_returns'] = (1 + signals['returns'].fillna(0)).cumprod()
        signals['cumulative_strategy'] = (1 + signals['strategy_returns']).cumprod()
        
        self.signals = signals
        self.positions = signals['position_combined']
        
        print(f"  信号生成完成: {len(signals)}条")
        print(f"  平均仓位: {signals['position_combined'].mean():.4f}")
        print(f"  最大仓位: {signals['position_combined'].max():.4f}")
        print(f"  最小仓位: {signals['position_combined'].min():.4f}")
        print(f"  买入信号数: {(signals['signal'] == 1).sum()}")
        print(f"  卖出信号数: {(signals['signal'] == -1).sum()}")
        
        return signals
    
    def evaluate_performance(self):
        """评估策略表现"""
        if self.signals is None:
            print("请先生成信号")
            return None
        
        print(f"\n[TimingStrategy] 策略表现评估...")
        
        results = {}
        
        # 基础统计
        results['total_return'] = self.signals['cumulative_strategy'].iloc[-1] - 1
        results['buy_hold_return'] = self.signals['cumulative_returns'].iloc[-1] - 1
        
        # 年化收益率
        n_days = len(self.signals)
        n_years = n_days / 252
        results['annual_return'] = (1 + results['total_return']) ** (1 / n_years) - 1 if n_years > 0 else 0
        results['buy_hold_annual'] = (1 + results['buy_hold_return']) ** (1 / n_years) - 1 if n_years > 0 else 0
        
        # 夏普比率
        excess_returns = self.signals['strategy_returns'] - 0.03/252
        if excess_returns.std() > 0:
            results['sharpe_ratio'] = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        else:
            results['sharpe_ratio'] = 0
        
        # 最大回撤
        cumulative = self.signals['cumulative_strategy']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        results['max_drawdown'] = drawdown.min()
        
        # 胜率
        winning_trades = (self.signals['strategy_returns'] > 0).sum()
        total_trades = (self.signals['strategy_returns'] != 0).sum()
        results['win_rate'] = winning_trades / total_trades if total_trades > 0 else 0
        
        # 波动率
        results['strategy_volatility'] = self.signals['strategy_returns'].std() * np.sqrt(252)
        results['buy_hold_volatility'] = self.signals['returns'].std() * np.sqrt(252)
        
        # 打印结果
        print(f"  总收益率: {results['total_return']*100:.2f}%")
        print(f"  买入持有收益率: {results['buy_hold_return']*100:.2f}%")
        print(f"  年化收益率: {results['annual_return']*100:.2f}%")
        print(f"  夏普比率: {results['sharpe_ratio']:.4f}")
        print(f"  最大回撤: {results['max_drawdown']*100:.2f}%")
        print(f"  胜率: {results['win_rate']*100:.2f}%")
        
        return results
    
    def plot_results(self, output_dir):
        """绘制结果图"""
        if self.signals is None:
            print("请先生成信号")
            return
        
        print(f"\n[TimingStrategy] 生成可视化图表...")
        
        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
        
        # 1. 价格与仓位
        ax1 = axes[0, 0]
        ax1.plot(self.price_data.index, self.price_data.values, linewidth=1.5, color='black', label='Price')
        ax1_twin = ax1.twinx()
        ax1_twin.fill_between(self.signals.index, 0, self.signals['position_combined'].values, 
                              alpha=0.3, color='blue', label='Position')
        ax1_twin.plot(self.signals.index, self.signals['position_combined'].values, 
                     linewidth=1.5, color='blue', label='Position')
        ax1.set_title(f'{self.symbol} - Price and Position', fontsize=12)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Price')
        ax1_twin.set_ylabel('Position')
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 2. 波动率与仓位
        ax2 = axes[0, 1]
        ax2.plot(self.signals.index, self.signals['volatility'].values, linewidth=1.5, color='orange', label='Volatility')
        ax2_twin = ax2.twinx()
        ax2_twin.plot(self.signals.index, self.signals['position_combined'].values, 
                     linewidth=1.5, color='blue', label='Position')
        ax2.set_title(f'{self.symbol} - Volatility and Position', fontsize=12)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Volatility')
        ax2_twin.set_ylabel('Position')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        # 3. 累计收益对比
        ax3 = axes[1, 0]
        ax3.plot(self.signals.index, self.signals['cumulative_returns'].values, 
                linewidth=2, color='gray', label='Buy & Hold', alpha=0.7)
        ax3.plot(self.signals.index, self.signals['cumulative_strategy'].values, 
                linewidth=2, color='blue', label='Strategy')
        ax3.set_title(f'{self.symbol} - Cumulative Returns', fontsize=12)
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Cumulative Returns')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 回撤
        ax4 = axes[1, 1]
        cumulative = self.signals['cumulative_strategy']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        ax4.fill_between(drawdown.index, 0, drawdown.values, color='red', alpha=0.5)
        ax4.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax4.set_title(f'{self.symbol} - Drawdown', fontsize=12)
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Drawdown (%)')
        ax4.grid(True, alpha=0.3)
        
        # 5. 信号分布
        ax5 = axes[2, 0]
        signals_count = self.signals['signal'].value_counts()
        colors = ['green' if x == 1 else 'red' if x == -1 else 'gray' for x in signals_count.index]
        ax5.bar(signals_count.index, signals_count.values, color=colors)
        ax5.set_title(f'{self.symbol} - Signal Distribution', fontsize=12)
        ax5.set_xlabel('Signal (-1: Sell, 0: Neutral, 1: Buy)')
        ax5.set_ylabel('Count')
        ax5.grid(True, alpha=0.3)
        
        # 6. 仓位分布
        ax6 = axes[2, 1]
        ax6.hist(self.signals['position_combined'].dropna(), bins=20, color='blue', alpha=0.7, edgecolor='black')
        ax6.axvline(x=0.5, color='red', linestyle='--', label='Mid Position')
        ax6.set_title(f'{self.symbol} - Position Distribution', fontsize=12)
        ax6.set_xlabel('Position')
        ax6.set_ylabel('Frequency')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        stock_output_dir = os.path.join(output_dir, self.symbol)
        if not os.path.exists(stock_output_dir):
            os.makedirs(stock_output_dir)
        
        plt.savefig(os.path.join(stock_output_dir, '择时策略结果.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  图表已保存: {stock_output_dir}/择时策略结果.png")
    
    def save_results(self, output_dir):
        """保存结果"""
        if self.signals is None:
            print("请先生成信号")
            return
        
        stock_output_dir = os.path.join(output_dir, self.symbol)
        if not os.path.exists(stock_output_dir):
            os.makedirs(stock_output_dir)
        
        self.signals.to_csv(os.path.join(stock_output_dir, '交易信号.csv'))
        print(f"  信号数据已保存: {stock_output_dir}/交易信号.csv")
        
        results = self.evaluate_performance()
        if results:
            with open(os.path.join(stock_output_dir, '策略结果.txt'), 'w', encoding='utf-8') as f:
                f.write(f"股票: {self.symbol}\n")
                f.write("=" * 50 + "\n")
                f.write("择时策略表现\n")
                f.write("=" * 50 + "\n\n")
                for key, value in results.items():
                    if isinstance(value, float):
                        if 'return' in key or 'drawdown' in key:
                            f.write(f"{key}: {value*100:.4f}%\n")
                        else:
                            f.write(f"{key}: {value:.4f}\n")
                    else:
                        f.write(f"{key}: {value}\n")
            print(f"  策略结果已保存: {stock_output_dir}/策略结果.txt")

# ============================================================================
# 主程序
# ============================================================================
def main():
    """主程序"""
    print("\n" + "=" * 80)
    print("时序择时策略主程序")
    print("=" * 80)
    
    # 1. 初始化模块
    print("\n[Main] 初始化模块...")
    data_loader = DataLoader('../../stocks_data_with_info.csv')
    vol_calculator = VolatilityCalculator()
    trend_detector = TrendDetector()
    position_manager = PositionManager(max_position=1.0, min_position=0.0)
    
    # 2. 加载数据
    try:
        data_loader.load_data()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请检查数据文件路径是否正确")
        return
    
    data_loader.preprocess()
    
    # 3. 选择所有股票，但只分析有足够数据的
    all_symbols = data_loader.symbols
    print(f"\n[Main] 总股票数量: {len(all_symbols)}")
    
    # 4. 创建输出目录
    output_dir = '时序择时策略结果'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 5. 策略回测
    all_results = {}
    valid_count = 0
    
    for symbol in all_symbols:
        print("\n" + "=" * 80)
        print(f"策略回测: {symbol}")
        print("=" * 80)
        
        strategy = TimingStrategy(
            symbol, data_loader, vol_calculator, trend_detector, position_manager
        )
        
        # 准备数据
        price, returns = strategy.prepare_data(start_date='2021-01-04', end_date='2024-12-31')
        
        # 检查数据是否有效
        if price is None or len(price) < 50:
            print(f"  跳过: {symbol} 数据不足")
            continue
        
        # 生成信号
        signals = strategy.generate_signals(
            vol_method='ewma',
            window=20,
            vol_threshold_low=0.15,
            vol_threshold_high=0.35
        )
        
        if signals is None:
            print(f"  跳过: {symbol} 信号生成失败")
            continue
        
        # 评估表现
        results = strategy.evaluate_performance()
        
        # 检查是否有效（总收益不为0或者有交易信号）
        if results and results['total_return'] != 0:
            all_results[symbol] = results
            valid_count += 1
            
            # 绘制图表
            strategy.plot_results(output_dir)
            
            # 保存结果
            strategy.save_results(output_dir)
        else:
            print(f"  跳过: {symbol} 策略无效（无交易信号或收益为0）")
            # 即使收益为0，也保存信号数据以便调试
            strategy.save_results(output_dir)
    
    # 6. 生成汇总报告
    print("\n" + "=" * 80)
    print("生成汇总报告")
    print("=" * 80)
    print(f"有效策略数量: {valid_count}/{len(all_symbols)}")
    
    with open(os.path.join(output_dir, '策略汇总报告.txt'), 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("时序择时策略汇总报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("策略说明:\n")
        f.write("-" * 60 + "\n")
        f.write("1. 基于波动率调整仓位：低波动时高仓位，高波动时低仓位\n")
        f.write("2. 结合趋势信号：上升趋势增加仓位，下降趋势减少仓位\n")
        f.write("3. 波动率计算方法：滚动20日标准差\n")
        f.write("4. 仓位范围：0%-100%\n")
        f.write("5. 波动率阈值：低=15%, 高=35%\n\n")
        
        f.write(f"有效策略数量: {valid_count}/{len(all_symbols)}\n\n")
        
        if all_results:
            f.write("各股票策略表现:\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'股票':<15} {'总收益(%)':<12} {'年化收益(%)':<14} {'夏普比率':<12} {'最大回撤(%)':<12} {'胜率(%)':<10}\n")
            f.write("-" * 120 + "\n")
            
            for symbol, results in all_results.items():
                if results:
                    f.write(f"{symbol:<15} {results['total_return']*100:<12.2f} "
                           f"{results['annual_return']*100:<14.2f} "
                           f"{results['sharpe_ratio']:<12.4f} "
                           f"{results['max_drawdown']*100:<12.2f} "
                           f"{results['win_rate']*100:<10.2f}\n")
        else:
            f.write("没有有效的策略结果\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("报告结束\n")
        f.write("=" * 80 + "\n")
    
    print(f"汇总报告已保存: {output_dir}/策略汇总报告.txt")
    
    # 打印汇总表格
    if all_results:
        print("\n各股票策略表现汇总:")
        print("-" * 120)
        print(f"{'股票':<15} {'总收益(%)':<12} {'年化收益(%)':<14} {'夏普比率':<12} {'最大回撤(%)':<12} {'胜率(%)':<10}")
        print("-" * 120)
        
        for symbol, results in all_results.items():
            if results:
                print(f"{symbol:<15} {results['total_return']*100:<12.2f} "
                      f"{results['annual_return']*100:<14.2f} "
                      f"{results['sharpe_ratio']:<12.4f} "
                      f"{results['max_drawdown']*100:<12.2f} "
                      f"{results['win_rate']*100:<10.2f}")
    else:
        print("\n没有有效的策略结果")
    
    print(f"\n所有结果已保存到目录: {output_dir}/")
    print("=" * 80)

if __name__ == "__main__":
    main()