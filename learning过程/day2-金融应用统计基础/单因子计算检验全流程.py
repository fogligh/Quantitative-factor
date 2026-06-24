"""
单因子计算与筛选全流程
full_factor_pipeline
从原始数据到因子筛选的完整流程，包含复杂因子构建、多重指标分析、分层检验
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from scipy import stats
from scipy.stats import skew, kurtosis, pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# 配置参数
# ============================================

# 获取当前脚本所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 输入文件路径（与脚本同目录）
INPUT_FILE = os.path.join(CURRENT_DIR, "data-65-66.csv")
OUTPUT_DIR = os.path.join(CURRENT_DIR, "factor_pipeline_results")

# 因子构建配置
LOOKBACK_WINDOWS = [5, 10, 20, 30, 60]

# 设置绘图样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')

# ============================================
# 1. 数据加载与清洗
# ============================================

class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, df):
        self.df = df.copy()
    
    def clean(self):
        """执行数据清洗"""
        print("="*60)
        print("【步骤1: 数据清洗】")
        print("="*60)
        
        # 1.1 日期处理
        self.df['trade_date'] = pd.to_datetime(self.df['trade_date'])
        self.df = self.df.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
        
        # 1.2 处理缺失值
        initial_len = len(self.df)
        self.df = self.df.dropna(subset=['close', 'high', 'low', 'open', 'vol'])
        
        # 1.3 价格异常值处理（3倍标准差）
        for col in ['close', 'high', 'low', 'open']:
            if col in self.df.columns:
                mean = self.df[col].mean()
                std = self.df[col].std()
                self.df = self.df[(self.df[col] > mean - 3*std) & (self.df[col] < mean + 3*std)]
        
        # 1.4 计算收益率
        self.df['daily_return'] = self.df.groupby('ts_code')['close'].pct_change()
        self.df['log_return'] = np.log(self.df['close'] / self.df.groupby('ts_code')['close'].shift(1))
        
        # 1.5 删除极端收益率（>30%）
        self.df = self.df[abs(self.df['daily_return']) < 0.3]
        
        cleaned_len = len(self.df)
        print(f"  ✓ 清洗前: {initial_len} 行")
        print(f"  ✓ 清洗后: {cleaned_len} 行")
        print(f"  ✓ 删除: {initial_len - cleaned_len} 行")
        
        return self.df

# ============================================
# 2. 因子构建器
# ============================================

class FactorBuilder:
    """复杂因子构建器"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.factor_dict = {}
        self.factor_formulas = {}
    
    def build_all_factors(self):
        """构建所有因子"""
        print("\n" + "="*60)
        print("【步骤2: 构建因子】")
        print("="*60)
        
        # 基础因子
        self._build_price_factors()
        self._build_return_factors()
        self._build_volatility_factors()
        self._build_volume_factors()
        
        # 复杂因子
        self._build_momentum_factors()
        self._build_reversal_factors()
        self._build_risk_adjusted_factors()
        self._build_technical_factors()
        
        # 高级因子
        self._build_cross_factors()
        self._build_ratio_factors()
        self._build_composite_factors()
        
        print(f"  ✓ 总共构建 {len(self.factor_dict)} 个因子")
        
        return self.factor_dict
    
    def _add_factor(self, name, series, formula):
        """添加因子到字典并记录公式"""
        self.factor_dict[name] = series
        self.factor_formulas[name] = formula
    
    def _build_price_factors(self):
        """价格因子"""
        df = self.df
        
        self._add_factor('close', df['close'], '收盘价')
        self._add_factor('open', df['open'], '开盘价')
        self._add_factor('high', df['high'], '最高价')
        self._add_factor('low', df['low'], '最低价')
        
        # 价格比率 - 同时存入DataFrame供后续使用
        df['hl_ratio'] = df['high'] / df['low']
        df['co_ratio'] = df['close'] / df['open']
        self._add_factor('hl_ratio', df['hl_ratio'], '最高价/最低价')
        self._add_factor('co_ratio', df['co_ratio'], '收盘价/开盘价')
        
        for w in LOOKBACK_WINDOWS:
            high_max = df.groupby('ts_code')['high'].rolling(w).max().reset_index(level=0, drop=True)
            low_min = df.groupby('ts_code')['low'].rolling(w).min().reset_index(level=0, drop=True)
            self._add_factor(f'pct_from_high_{w}', (df['close'] / high_max - 1), f'相对{w}日高点位置: close/high_max-1')
            self._add_factor(f'pct_from_low_{w}', (df['close'] / low_min - 1), f'相对{w}日低点位置: close/low_min-1')
            self._add_factor(f'range_{w}', (high_max - low_min) / low_min, f'{w}日价格区间: (high_max-low_min)/low_min')
    
    def _build_return_factors(self):
        """收益率因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            ret = df.groupby('ts_code')['close'].pct_change(w)
            df[f'return_{w}d'] = ret
            self._add_factor(f'return_{w}d', ret, f'{w}日收益率: close/close.shift({w})-1')
        
        for w in LOOKBACK_WINDOWS:
            log_ret = df.groupby('ts_code')['close'].apply(
                lambda x: np.log(x / x.shift(w))
            ).reset_index(level=0, drop=True)
            df[f'log_return_{w}d'] = log_ret
            self._add_factor(f'log_return_{w}d', log_ret, f'{w}日对数收益率: ln(close/close.shift({w}))')
        
        for w in LOOKBACK_WINDOWS:
            market_ret = df.groupby('trade_date')[f'return_{w}d'].mean()
            if isinstance(market_ret, pd.Series):
                df[f'market_return_{w}d'] = df['trade_date'].map(market_ret.to_dict())
            else:
                df[f'market_return_{w}d'] = market_ret
            excess = df[f'return_{w}d'] - df[f'market_return_{w}d']
            df[f'excess_return_{w}d'] = excess
            self._add_factor(f'excess_return_{w}d', excess, f'{w}日超额收益: return_{w}d - market_return_{w}d')
        
        daily_market = df.groupby('trade_date')['daily_return'].mean()
        if isinstance(daily_market, pd.Series):
            df['market_return'] = df['trade_date'].map(daily_market.to_dict())
        else:
            df['market_return'] = daily_market
        excess = df['daily_return'] - df['market_return']
        self._add_factor('excess_return', excess, '每日超额收益: daily_return - market_return')
    
    def _build_volatility_factors(self):
        """波动率因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            vol = df.groupby('ts_code')['daily_return'].rolling(w).std().reset_index(level=0, drop=True)
            self._add_factor(f'volatility_{w}', vol, f'{w}日波动率: std(daily_return, {w})')
        
        for w1, w2 in [(5, 20), (10, 30), (20, 60)]:
            if f'volatility_{w1}' in self.factor_dict and f'volatility_{w2}' in self.factor_dict:
                ratio = self.factor_dict[f'volatility_{w1}'] / self.factor_dict[f'volatility_{w2}']
                self._add_factor(f'vol_ratio_{w1}_{w2}', ratio, f'波动率比率: volatility_{w1}/volatility_{w2}')
        
        for w in LOOKBACK_WINDOWS:
            range_vol = df.groupby('ts_code')['hl_ratio'].rolling(w).std().reset_index(level=0, drop=True)
            self._add_factor(f'range_volatility_{w}', range_vol, f'{w}日价格区间波动率: std(hl_ratio, {w})')
        
        for w in LOOKBACK_WINDOWS:
            neg_returns = df['daily_return'].clip(upper=0)
            temp_df = pd.DataFrame({
                'ts_code': df['ts_code'],
                'neg_return': neg_returns
            })
            downside_vol = temp_df.groupby('ts_code')['neg_return'].rolling(w).std().reset_index(level=0, drop=True)
            self._add_factor(f'downside_vol_{w}', downside_vol, f'{w}日下行波动率: std(negative_returns, {w})')
    
    def _build_volume_factors(self):
        """成交量因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            vol_ma = df.groupby('ts_code')['vol'].rolling(w).mean().reset_index(level=0, drop=True)
            self._add_factor(f'volume_ma_{w}', vol_ma, f'{w}日均成交量: ma(volume, {w})')
        
        vol_ratio = df['vol'] / self.factor_dict['volume_ma_20']
        self._add_factor('volume_ratio', vol_ratio, '量比: volume / volume_ma_20')
        
        for w in LOOKBACK_WINDOWS:
            vol_change = df.groupby('ts_code')['vol'].pct_change(w)
            self._add_factor(f'volume_change_{w}', vol_change, f'{w}日成交量变化率: volume.pct_change({w})')
        
        for w in LOOKBACK_WINDOWS:
            mfi = df.groupby('ts_code')['vol'].rolling(w).apply(
                lambda x: (x[x.index < x.index[-1]].sum() / x.sum()) if x.sum() > 0 else 0.5
            ).reset_index(level=0, drop=True)
            self._add_factor(f'money_flow_{w}', mfi, f'{w}日资金流量指标: rolling_volume_flow({w})')
    
    def _build_momentum_factors(self):
        """动量因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            def weighted_momentum(x):
                if len(x) == 0:
                    return 0
                weights = np.exp(np.linspace(0, 1, len(x)))
                return np.sum(x * weights) / np.sum(weights)
            
            momentum = df.groupby('ts_code')['daily_return'].rolling(w).apply(
                weighted_momentum
            ).reset_index(level=0, drop=True)
            self._add_factor(f'momentum_wgt_{w}', momentum, f'{w}日加权动量: weighted_sum(returns, {w})')
        
        for w in LOOKBACK_WINDOWS:
            w2 = min(w * 2, 60)
            if f'return_{w2}d' in self.factor_dict:
                osc = self.factor_dict[f'return_{w}d'] - self.factor_dict[f'return_{w2}d']
                self._add_factor(f'momentum_osc_{w}', osc, f'{w}日动量震荡: return_{w}d - return_{w2}d')
    
    def _build_reversal_factors(self):
        """反转因子"""
        df = self.df
        
        for w in [1, 2, 3, 5]:
            rev = -df.groupby('ts_code')['close'].pct_change(w)
            self._add_factor(f'reversal_{w}d', rev, f'{w}日反转因子: -return_{w}d')
        
        for w in LOOKBACK_WINDOWS:
            if f'return_{w}d' in self.factor_dict and f'volatility_{w}' in self.factor_dict:
                rev_adj = -self.factor_dict[f'return_{w}d'] / (self.factor_dict[f'volatility_{w}'] + 1e-8)
                self._add_factor(f'reversal_adj_{w}', rev_adj, f'{w}日调整反转: -return_{w}d / volatility_{w}')
    
    def _build_risk_adjusted_factors(self):
        """风险调整因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            if f'return_{w}d' in self.factor_dict and f'volatility_{w}' in self.factor_dict:
                sharpe = self.factor_dict[f'return_{w}d'] / (self.factor_dict[f'volatility_{w}'] + 1e-8)
                self._add_factor(f'sharpe_{w}', sharpe, f'{w}日夏普比率: return_{w}d / volatility_{w}')
        
        for w in LOOKBACK_WINDOWS:
            if f'return_{w}d' in self.factor_dict and f'downside_vol_{w}' in self.factor_dict:
                sortino = self.factor_dict[f'return_{w}d'] / (self.factor_dict[f'downside_vol_{w}'] + 1e-8)
                self._add_factor(f'sortino_{w}', sortino, f'{w}日索提诺比率: return_{w}d / downside_vol_{w}')
        
        for w in LOOKBACK_WINDOWS:
            cum_ret = df.groupby('ts_code')['daily_return'].rolling(w).apply(
                lambda x: (1 + x).prod() - 1
            ).reset_index(level=0, drop=True)
            high_max = df.groupby('ts_code')['close'].rolling(w).max().reset_index(level=0, drop=True)
            drawdown = (df['close'] / high_max - 1)
            max_dd = drawdown.groupby(df['ts_code']).rolling(w).min().reset_index(level=0, drop=True)
            calmar = cum_ret / (-max_dd + 1e-8)
            self._add_factor(f'calmar_{w}', calmar, f'{w}日卡尔玛比率: return_{w}d / max_drawdown_{w}')
    
    def _build_technical_factors(self):
        """技术指标因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            delta = df.groupby('ts_code')['close'].diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.groupby(df['ts_code']).rolling(w).mean().reset_index(level=0, drop=True)
            avg_loss = loss.groupby(df['ts_code']).rolling(w).mean().reset_index(level=0, drop=True)
            rs = avg_gain / (avg_loss + 1e-8)
            rsi = 100 - (100 / (1 + rs))
            self._add_factor(f'rsi_{w}', rsi, f'{w}日RSI: 100 - 100/(1+avg_gain/avg_loss)')
        
        for fast, slow in [(12, 26), (8, 17), (5, 13)]:
            ema_fast = df.groupby('ts_code')['close'].apply(
                lambda x: x.ewm(span=fast, adjust=False).mean()
            ).reset_index(level=0, drop=True)
            ema_slow = df.groupby('ts_code')['close'].apply(
                lambda x: x.ewm(span=slow, adjust=False).mean()
            ).reset_index(level=0, drop=True)
            macd = ema_fast - ema_slow
            self._add_factor(f'macd_{fast}_{slow}', macd, f'MACD({fast},{slow}): EMA_{fast} - EMA_{slow}')
        
        for w in LOOKBACK_WINDOWS:
            ma = df.groupby('ts_code')['close'].rolling(w).mean().reset_index(level=0, drop=True)
            std = df.groupby('ts_code')['close'].rolling(w).std().reset_index(level=0, drop=True)
            bb_pos = (df['close'] - ma) / (2 * std + 1e-8)
            bb_width = std / (ma + 1e-8)
            self._add_factor(f'bb_position_{w}', bb_pos, f'{w}日布林带位置: (close-MA)/(2*STD)')
            self._add_factor(f'bb_width_{w}', bb_width, f'{w}日布林带宽度: STD/MA')
    
    def _build_cross_factors(self):
        """交叉因子"""
        df = self.df
        
        for w in LOOKBACK_WINDOWS:
            ma = df.groupby('ts_code')['close'].rolling(w).mean().reset_index(level=0, drop=True)
            cross = df['close'] / ma - 1
            self._add_factor(f'price_ma_cross_{w}', cross, f'价格与{w}日均线交叉: close/MA_{w}-1')
        
        for w1, w2 in [(5, 20), (10, 30), (20, 60)]:
            ma1 = df.groupby('ts_code')['close'].rolling(w1).mean().reset_index(level=0, drop=True)
            ma2 = df.groupby('ts_code')['close'].rolling(w2).mean().reset_index(level=0, drop=True)
            cross = ma1 / ma2 - 1
            self._add_factor(f'ma_cross_{w1}_{w2}', cross, f'均线交叉: MA_{w1}/MA_{w2}-1')
        
        for w1, w2, w3 in [(5, 10, 20), (10, 20, 30), (20, 30, 60)]:
            ma1 = df.groupby('ts_code')['close'].rolling(w1).mean().reset_index(level=0, drop=True)
            ma2 = df.groupby('ts_code')['close'].rolling(w2).mean().reset_index(level=0, drop=True)
            ma3 = df.groupby('ts_code')['close'].rolling(w3).mean().reset_index(level=0, drop=True)
            triple = (ma1 + ma2 + ma3) / 3 / df['close'] - 1
            self._add_factor(f'ma_triple_{w1}_{w2}_{w3}', triple, f'三重均线: (MA_{w1}+MA_{w2}+MA_{w3})/(3*close)-1')
    
    def _build_ratio_factors(self):
        """比率因子"""
        df = self.df
        
        pv_ratio = df['close'] / (df['vol'] + 1e-8)
        self._add_factor('price_volume_ratio', pv_ratio, '价格成交量比: close/volume')
        
        if 'volatility_20' in self.factor_dict and 'volume_ma_20' in self.factor_dict:
            vv_ratio = self.factor_dict['volatility_20'] / (self.factor_dict['volume_ma_20'] + 1e-8)
            self._add_factor('vol_volume_ratio', vv_ratio, '波动率成交量比: volatility_20/volume_ma_20')
        
        amplitude = (df['high'] - df['low']) / (df['close'] + 1e-8)
        amp_return = amplitude / (abs(df['daily_return']) + 1e-8)
        self._add_factor('amplitude', amplitude, '振幅: (high-low)/close')
        self._add_factor('amp_return_ratio', amp_return, '振幅收益率比: amplitude/|return|')
    
    def _build_composite_factors(self):
        """复合因子"""
        df = self.df
        
        momentum_20 = self.factor_dict.get('return_20d', 0)
        reversal_5 = self.factor_dict.get('reversal_5d', 0)
        if not isinstance(momentum_20, int) and not isinstance(reversal_5, int):
            combo = 0.7 * momentum_20 + 0.3 * reversal_5
            self._add_factor('combo_momentum_reversal', combo, '动量反转复合: 0.7*return_20d + 0.3*reversal_5d')
        
        if 'sharpe_20' in self.factor_dict and 'volatility_20' in self.factor_dict:
            quality = self.factor_dict['sharpe_20'] / (self.factor_dict['volatility_20'] + 1e-8)
            self._add_factor('quality_factor', quality, '质量因子: sharpe_20/volatility_20')
        
        for w in LOOKBACK_WINDOWS:
            if f'return_{w}d' in self.factor_dict and f'volatility_{w}' in self.factor_dict:
                vol_max = self.factor_dict[f'volatility_{w}'].max()
                if vol_max > 0:
                    vol_norm = 1 - self.factor_dict[f'volatility_{w}'] / vol_max
                else:
                    vol_norm = 0
                combo = self.factor_dict[f'return_{w}d'] * 0.5 + self.factor_dict[f'sharpe_{w}'] * 0.3 + vol_norm * 0.2
                self._add_factor(f'combo_momentum_{w}', combo, f'{w}日综合动量: 0.5*return + 0.3*sharpe + 0.2*vol_norm')
        
        for w in LOOKBACK_WINDOWS:
            ma = df.groupby('ts_code')['close'].rolling(w).mean().reset_index(level=0, drop=True)
            trend = df['close'] / ma - 1
            if f'volatility_{w}' in self.factor_dict:
                strength = trend / (self.factor_dict[f'volatility_{w}'] + 1e-8)
                self._add_factor(f'trend_strength_{w}', strength, f'{w}日趋势强度: trend/volatility_{w}')


# ============================================
# 3. 因子评估器
# ============================================

class FactorEvaluator:
    """因子评估器"""
    
    def __init__(self, df, factor_dict):
        self.df = df
        self.factor_dict = factor_dict
        self.results = {}
    
    def evaluate_all(self):
        """评估所有因子"""
        print("\n" + "="*60)
        print("【步骤3: 因子评估】")
        print("="*60)
        
        # 获取目标变量（未来收益率）
        self.df['future_return'] = self.df.groupby('ts_code')['close'].shift(-1) / self.df['close'] - 1
        self.df['future_return_5d'] = self.df.groupby('ts_code')['close'].shift(-5) / self.df['close'] - 1
        self.df['future_return_20d'] = self.df.groupby('ts_code')['close'].shift(-20) / self.df['close'] - 1
        
        for name, series in self.factor_dict.items():
            if series is None or len(series) == 0:
                continue
            
            # 确保因子是Series
            if not isinstance(series, pd.Series):
                continue
            
            # 评估因子
            result = self._evaluate_single_factor(name, series)
            if result:
                self.results[name] = result
        
        # 汇总结果
        self.summary_df = pd.DataFrame(self.results).T
        self.summary_df = self.summary_df.sort_values('composite_score', ascending=False)
        
        print(f"  ✓ 成功评估 {len(self.results)} 个因子")
        
        return self.summary_df
    
    def _evaluate_single_factor(self, name, series):
        """评估单个因子"""
        try:
            # 合并数据
            data = pd.DataFrame({
                'factor': series,
                'return': self.df['future_return'],
                'return_5d': self.df['future_return_5d'],
                'return_20d': self.df['future_return_20d'],
                'ts_code': self.df['ts_code']
            }).dropna()
            
            if len(data) < 30:
                return None
            
            factor = data['factor']
            returns = data['return']
            
            # ---- 1. IC指标 ----
            ic = pearsonr(factor, returns)[0]
            rank_ic = spearmanr(factor, returns)[0]
            
            # ---- 2. 多空收益 ----
            quantiles = pd.qcut(factor, 5, labels=False, duplicates='drop')
            if quantiles.nunique() < 2:
                return None
            
            group_returns = returns.groupby(quantiles).mean()
            long_short = group_returns.iloc[-1] - group_returns.iloc[0]
            long_short_ratio = group_returns.iloc[-1] / (group_returns.iloc[0] + 1e-8)
            
            # ---- 3. 单调性 ----
            monotonic_corr = spearmanr(range(len(group_returns)), group_returns)[0]
            monotonic_p = spearmanr(range(len(group_returns)), group_returns)[1]
            
            # ---- 4. 分组收益标准差（区分度） ----
            group_std = group_returns.std()
            discrimination = long_short / (group_std + 1e-8)
            
            # ---- 5. 因子稳定性（滚动IC均值） ----
            rolling_ic = []
            for i in range(20, len(data), 10):
                if i < len(data):
                    ic_roll = pearsonr(factor.iloc[i-20:i], returns.iloc[i-20:i])[0]
                    rolling_ic.append(ic_roll)
            
            ic_stability = np.std(rolling_ic) if len(rolling_ic) > 0 else 0
            
            # ---- 6. 因子覆盖率 ----
            coverage = len(data) / len(self.df)
            
            # ---- 7. 因子换手率 ----
            if len(data) > 1:
                turnover = (factor.diff() != 0).mean()
            else:
                turnover = 0
            
            # ---- 8. 极端值比例 ----
            extreme_ratio = ((factor > factor.mean() + 3*factor.std()) | 
                           (factor < factor.mean() - 3*factor.std())).mean()
            
            # ---- 9. 不同预测期IC ----
            ic_5d = pearsonr(factor, data['return_5d'])[0]
            ic_20d = pearsonr(factor, data['return_20d'])[0]
            
            # ---- 10. 分组收益方差分析 ----
            f_stat, f_p = stats.f_oneway(*[returns[quantiles == i] for i in range(quantiles.nunique())])
            
            # ---- 11. 因子偏度与峰度 ----
            factor_skew = skew(factor)
            factor_kurt = kurtosis(factor)
            
            # ---- 12. 年化夏普比率（因子收益） ----
            factor_returns = factor.diff() / factor.shift(1)
            factor_sharpe = factor_returns.mean() / factor_returns.std() * np.sqrt(252) if factor_returns.std() > 0 else 0
            
            # ---- 综合得分 ----
            weights = {
                'ic': 0.25,
                'rank_ic': 0.15,
                'long_short': 0.20,
                'monotonic': 0.15,
                'discrimination': 0.10,
                'ic_stability': 0.05,
                'coverage': 0.05,
                'factor_sharpe': 0.05
            }
            
            # 归一化得分
            scores = {}
            for key, value in [
                ('ic', abs(ic)),
                ('rank_ic', abs(rank_ic)),
                ('long_short', abs(long_short) * 100),
                ('monotonic', abs(monotonic_corr)),
                ('discrimination', abs(discrimination)),
                ('ic_stability', 1 - min(ic_stability / 0.5, 1)),
                ('coverage', coverage),
                ('factor_sharpe', factor_sharpe if factor_sharpe > 0 else 0)
            ]:
                scores[key] = value
            
            composite_score = sum(scores.get(k, 0) * weights.get(k, 0) for k in weights.keys())
            
            return {
                'name': name,
                'ic': ic,
                'rank_ic': rank_ic,
                'long_short': long_short,
                'long_short_ratio': long_short_ratio,
                'monotonic_corr': monotonic_corr,
                'monotonic_p': monotonic_p,
                'discrimination': discrimination,
                'ic_stability': ic_stability,
                'coverage': coverage,
                'turnover': turnover,
                'extreme_ratio': extreme_ratio,
                'ic_5d': ic_5d,
                'ic_20d': ic_20d,
                'f_stat': f_stat,
                'f_p': f_p,
                'factor_skew': factor_skew,
                'factor_kurt': factor_kurt,
                'factor_sharpe': factor_sharpe,
                'composite_score': composite_score,
                'n_obs': len(data),
                'group_returns': group_returns.tolist()
            }
        except Exception as e:
            return None

# ============================================
# 4. 分层检验器
# ============================================

class QuantileTester:
    """分层检验器"""
    
    def __init__(self, df, factor_dict):
        self.df = df
        self.factor_dict = factor_dict
        self.results = {}
    
    def test_top_factors(self, top_factors):
        """对选出的因子进行分层检验"""
        print("\n" + "="*60)
        print("【步骤4: 分层检验】")
        print("="*60)
        
        for factor_name in top_factors:
            if factor_name not in self.factor_dict:
                continue
            
            series = self.factor_dict[factor_name]
            if series is None or len(series) == 0:
                continue
            
            result = self._test_single_factor(factor_name, series)
            if result:
                self.results[factor_name] = result
        
        return self.results
    
    def _test_single_factor(self, name, series):
        """对单个因子进行分层检验"""
        try:
            data = pd.DataFrame({
                'factor': series,
                'return': self.df['future_return'],
                'ts_code': self.df['ts_code'],
                'trade_date': self.df['trade_date']
            }).dropna()
            
            if len(data) < 30:
                return None
            
            # 分5组
            data['quantile'] = pd.qcut(data['factor'], 5, labels=[1,2,3,4,5], duplicates='drop')
            
            # 计算各组累计收益
            daily_returns = data.groupby(['trade_date', 'quantile'])['return'].mean().unstack()
            cum_returns = (1 + daily_returns).cumprod()
            
            # 多空收益
            long_short = cum_returns[5] - cum_returns[1]
            
            # 各组成效
            final_returns = cum_returns.iloc[-1] - 1
            
            # 最大回撤
            max_drawdowns = {}
            for q in cum_returns.columns:
                rolling_max = cum_returns[q].expanding().max()
                drawdown = (cum_returns[q] - rolling_max) / rolling_max
                max_drawdowns[q] = drawdown.min()
            
            # 夏普比率
            sharpe_ratios = {}
            for q in daily_returns.columns:
                q_returns = daily_returns[q].dropna()
                if len(q_returns) > 1 and q_returns.std() > 0:
                    sharpe_ratios[q] = q_returns.mean() / q_returns.std() * np.sqrt(252)
                else:
                    sharpe_ratios[q] = 0
            
            return {
                'factor_name': name,
                'cum_returns': cum_returns,
                'long_short': long_short,
                'final_returns': final_returns,
                'max_drawdowns': max_drawdowns,
                'sharpe_ratios': sharpe_ratios,
                'daily_returns': daily_returns,
                'n_obs': len(data)
            }
        except Exception as e:
            return None

# ============================================
# 5. 绘图与报告生成
# ============================================

class ReportGenerator:
    """报告生成器"""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_reports(self, summary_df, quantile_results, factor_formulas, top_n=10):
        """生成所有报告"""
        print("\n" + "="*60)
        print("【步骤5: 生成报告】")
        print("="*60)
        
        # 选取Top N因子
        top_factors = summary_df.head(top_n)['name'].tolist()
        
        # 1. 绘制因子排名
        self._plot_factor_ranking(summary_df.head(20))
        
        # 2. 绘制因子评估雷达图
        self._plot_factor_radar(top_factors, summary_df)
        
        # 3. 绘制分层检验结果
        for factor_name in top_factors:
            if factor_name in quantile_results:
                self._plot_quantile_results(factor_name, quantile_results[factor_name])
        
        # 4. 绘制因子对比图
        self._plot_factor_comparison(top_factors, summary_df, quantile_results)
        
        # 5. 生成文本报告（传入因子公式）
        self._generate_text_report(summary_df, top_factors, quantile_results, factor_formulas)
        
        print(f"  ✓ 报告已保存至: {self.output_dir}")
    
    def _plot_factor_ranking(self, summary_df):
        """绘制因子排名图"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. 综合得分排名
        ax1 = axes[0]
        top = summary_df.head(15)
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top)))
        ax1.barh(top['name'], top['composite_score'], color=colors, alpha=0.8)
        ax1.set_xlabel('Composite Score', fontsize=12)
        ax1.set_title('Factor Composite Score Ranking', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # 2. IC排名
        ax2 = axes[1]
        colors_ic = ['#2ecc71' if x > 0 else '#e74c3c' for x in top['ic']]
        ax2.barh(top['name'], top['ic'], color=colors_ic, alpha=0.8)
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('IC', fontsize=12)
        ax2.set_title('Factor IC Ranking', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. 多空收益排名
        ax3 = axes[2]
        colors_ls = ['#2ecc71' if x > 0 else '#e74c3c' for x in top['long_short']]
        ax3.barh(top['name'], top['long_short'] * 100, color=colors_ls, alpha=0.8)
        ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_xlabel('Long-Short Return (%)', fontsize=12)
        ax3.set_title('Factor Long-Short Ranking', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle('Top 15 Factor Performance Ranking', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'factor_ranking.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_factor_radar(self, top_factors, summary_df):
        """绘制因子雷达图"""
        metrics = ['ic', 'rank_ic', 'long_short', 'monotonic_corr', 'discrimination', 'factor_sharpe']
        
        # 归一化
        plot_data = summary_df[summary_df['name'].isin(top_factors)].copy()
        for metric in metrics:
            if metric in plot_data.columns:
                max_val = plot_data[metric].abs().max()
                if max_val > 0:
                    plot_data[f'{metric}_norm'] = plot_data[metric] / max_val
                else:
                    plot_data[f'{metric}_norm'] = 0
        
        if len(plot_data) == 0:
            return
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        metric_labels = ['IC', 'Rank IC', 'LS Return', 'Monotonic', 'Discrimination', 'Sharpe']
        
        for _, row in plot_data.iterrows():
            values = [row.get(f'{m}_norm', 0) for m in metrics]
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=row['name'][:15], alpha=0.7)
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_title('Factor Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'factor_radar.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_quantile_results(self, factor_name, result):
        """绘制分层检验结果"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        cum_returns = result['cum_returns']
        
        # 1. 分层累计收益
        ax1 = axes[0, 0]
        for q in cum_returns.columns:
            ax1.plot(cum_returns.index, cum_returns[q], label=f'Q{q}', linewidth=2)
        ax1.plot(result['long_short'].index, result['long_short'] + 1, 
                 label='Long-Short', linewidth=2, color='black', linestyle='--')
        ax1.axhline(y=1, color='gray', linestyle='-', linewidth=0.5)
        ax1.set_title(f'{factor_name} - Cumulative Returns by Quantile', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('NAV')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 2. 最终收益
        ax2 = axes[0, 1]
        final_returns = result['final_returns'] * 100
        colors_bar = ['#e74c3c' if x < 0 else '#2ecc71' for x in final_returns.values]
        ax2.bar(final_returns.index, final_returns.values, color=colors_bar, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_title(f'{factor_name} - Final Returns by Quantile', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Quantile Group')
        ax2.set_ylabel('Return (%)')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. 夏普比率
        ax3 = axes[1, 0]
        sharpe = result['sharpe_ratios']
        ax3.bar(sharpe.keys(), sharpe.values(), color='#3498db', alpha=0.7)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_title(f'{factor_name} - Sharpe Ratio by Quantile', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Quantile Group')
        ax3.set_ylabel('Sharpe Ratio')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. 最大回撤
        ax4 = axes[1, 1]
        drawdowns = result['max_drawdowns']
        colors_dd = ['#e74c3c' if x < -0.2 else '#f39c12' if x < -0.1 else '#2ecc71' 
                     for x in drawdowns.values()]
        ax4.bar(drawdowns.keys(), [x * 100 for x in drawdowns.values()], 
                color=colors_dd, alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_title(f'{factor_name} - Max Drawdown by Quantile', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Quantile Group')
        ax4.set_ylabel('Max Drawdown (%)')
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Quantile Analysis: {factor_name}', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'quantile_{factor_name}.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_factor_comparison(self, top_factors, summary_df, quantile_results):
        """绘制因子对比图"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. IC对比
        ax1 = axes[0, 0]
        data = summary_df[summary_df['name'].isin(top_factors)]
        colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in data['ic']]
        ax1.barh(data['name'], data['ic'], color=colors, alpha=0.7)
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_xlabel('IC', fontsize=12)
        ax1.set_title('IC Comparison', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # 2. 多空收益对比
        ax2 = axes[0, 1]
        ax2.barh(data['name'], data['long_short'] * 100, color='#e67e22', alpha=0.7)
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Long-Short Return (%)', fontsize=12)
        ax2.set_title('Long-Short Return Comparison', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. 综合得分
        ax3 = axes[1, 0]
        ax3.barh(data['name'], data['composite_score'], color='#9b59b6', alpha=0.7)
        ax3.set_xlabel('Composite Score', fontsize=12)
        ax3.set_title('Composite Score Comparison', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        
        # 4. 多空累计收益（选前3个因子）
        ax4 = axes[1, 1]
        for factor_name in top_factors[:3]:
            if factor_name in quantile_results:
                ls = quantile_results[factor_name]['long_short']
                ax4.plot(ls.index, ls, label=factor_name, linewidth=2)
        ax4.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        ax4.set_xlabel('Date', fontsize=12)
        ax4.set_ylabel('Long-Short Return', fontsize=12)
        ax4.set_title('Top 3 Factor Long-Short Performance', fontsize=12, fontweight='bold')
        ax4.legend(loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle('Top 10 Factor Performance Comparison', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'factor_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _get_factor_type(self, factor_name):
        """根据因子名称判断因子类型"""
        if 'return' in factor_name or 'excess' in factor_name:
            return '收益率因子'
        elif 'volatility' in factor_name or 'vol_' in factor_name or 'downside' in factor_name or 'range_volatility' in factor_name:
            return '波动率因子'
        elif 'volume' in factor_name or 'money_flow' in factor_name:
            return '成交量因子'
        elif 'momentum' in factor_name or 'reversal' in factor_name:
            return '动量/反转因子'
        elif 'sharpe' in factor_name or 'sortino' in factor_name or 'calmar' in factor_name:
            return '风险调整因子'
        elif 'rsi' in factor_name or 'macd' in factor_name or 'bb_' in factor_name:
            return '技术指标因子'
        elif 'cross' in factor_name or 'ma_' in factor_name or 'triple' in factor_name:
            return '交叉因子'
        elif 'ratio' in factor_name or 'amplitude' in factor_name or 'amp_' in factor_name:
            return '比率因子'
        elif 'combo' in factor_name or 'quality' in factor_name or 'trend_strength' in factor_name:
            return '复合因子'
        elif 'close' in factor_name or 'open' in factor_name or 'high' in factor_name or 'low' in factor_name:
            return '价格因子'
        else:
            return '其他因子'
    
    def _generate_text_report(self, summary_df, top_factors, quantile_results, factor_formulas):
        """生成文本报告（包含因子公式）"""
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("单因子计算与筛选全流程报告")
        report_lines.append("="*80)
        report_lines.append("")
        
        report_lines.append("1. 因子评估汇总")
        report_lines.append("-"*60)
        report_lines.append("总因子数: " + str(len(summary_df)))
        report_lines.append("Top 10 因子:")
        
        for i in range(min(10, len(summary_df))):
            row = summary_df.iloc[i]
            factor_name = str(row['name'])
            ic_val = str(round(float(row['ic']), 4))
            ls_val = str(round(float(row['long_short']) * 100, 2))
            score_val = str(round(float(row['composite_score']), 4))
            line = "  " + str(i + 1) + ". " + factor_name + ": IC=" + ic_val + ", LS=" + ls_val + "%, Score=" + score_val
            report_lines.append(line)
        
        report_lines.append("")
        report_lines.append("2. Top 10 因子详细指标")
        report_lines.append("-"*60)
        display_cols = ['name', 'ic', 'rank_ic', 'long_short', 'monotonic_corr', 
                      'discrimination', 'factor_sharpe', 'composite_score']
        top10 = summary_df.head(10)[display_cols].copy()
        for col in top10.columns:
            if col != 'name':
                top10[col] = top10[col].apply(lambda x: f"{float(x):.6f}")
        report_lines.append(top10.to_string(index=False))
        
        report_lines.append("")
        report_lines.append("3. 分层检验结果")
        report_lines.append("-"*60)
        for factor_name in top_factors:
            if factor_name in quantile_results:
                result = quantile_results[factor_name]
                report_lines.append("")
                report_lines.append(factor_name + ":")
                ls_return = str(round(float(result['long_short'].iloc[-1]) * 100, 2))
                report_lines.append("  多空累计收益: " + ls_return + "%")
                final_returns_dict = {str(k): float(v) for k, v in result['final_returns'].to_dict().items()}
                report_lines.append("  分组最终收益: " + str(final_returns_dict))
        
        report_lines.append("")
        report_lines.append("4. 推荐使用的因子")
        report_lines.append("-"*60)
        for i in range(len(top_factors)):
            report_lines.append("  " + str(i + 1) + ". " + top_factors[i])
        
        # 新增：Top 10 因子公式
        report_lines.append("")
        report_lines.append("5. Top 10 因子公式")
        report_lines.append("-"*60)
        for i, factor_name in enumerate(top_factors, 1):
            formula = factor_formulas.get(factor_name, "公式未记录")
            factor_type = self._get_factor_type(factor_name)
            report_lines.append("  " + str(i) + ". " + factor_name)
            report_lines.append("     公式: " + formula)
            report_lines.append("     类型: " + factor_type)
            report_lines.append("")
        
        report_lines.append("")
        report_lines.append("="*80)
        report_lines.append("报告生成完成")
        report_lines.append("="*80)
        
        # 写入文件
        with open(os.path.join(self.output_dir, 'pipeline_report.txt'), 'w', encoding='utf-8') as f:
            f.write("\n".join(report_lines))


# ============================================
# 6. 主程序
# ============================================

def main():
    """主程序"""
    
    print("="*80)
    print("单因子计算与筛选全流程系统")
    print("="*80)
    
    # 检查输入文件
    if not os.path.exists(INPUT_FILE):
        print(f"✗ 错误：找不到文件 {INPUT_FILE}")
        print(f"  请确保 data-65-66.csv 与脚本在同一目录")
        return
    
    # 1. 数据清洗
    df = pd.read_csv(INPUT_FILE)
    cleaner = DataCleaner(df)
    df_cleaned = cleaner.clean()
    
    # 2. 构建因子
    builder = FactorBuilder(df_cleaned)
    factor_dict = builder.build_all_factors()
    factor_formulas = builder.factor_formulas  # 获取因子公式
    
    # 3. 因子评估
    evaluator = FactorEvaluator(df_cleaned, factor_dict)
    summary_df = evaluator.evaluate_all()
    
    if len(summary_df) == 0:
        print("✗ 没有有效因子")
        return
    
    # 4. 选取Top 10因子
    top_10 = summary_df.head(10)['name'].tolist()
    print(f"\n✓ Top 10 因子: {top_10}")
    
    # 5. 分层检验
    tester = QuantileTester(df_cleaned, factor_dict)
    quantile_results = tester.test_top_factors(top_10)
    
    # 6. 生成报告
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    reporter = ReportGenerator(OUTPUT_DIR)
    reporter.generate_reports(summary_df, quantile_results, factor_formulas, top_n=10)
    
    print("\n" + "="*80)
    print("【全流程完成】")
    print("="*80)
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"生成因子数: {len(factor_dict)}")
    print(f"有效因子数: {len(summary_df)}")
    print(f"最终选中: {len(top_10)} 个因子")
    
    print("\n选中的Top 10因子:")
    for i, factor_name in enumerate(top_10, 1):
        row = summary_df[summary_df['name'] == factor_name].iloc[0]
        print(f"  {i:2d}. {factor_name:30s} IC={row['ic']:6.4f} LS={row['long_short']*100:8.4f}% Score={row['composite_score']:6.4f}")
    
    print("\n" + "="*80)
    print("✓ 全流程执行完成！")
    print("="*80)


if __name__ == "__main__":
    main()