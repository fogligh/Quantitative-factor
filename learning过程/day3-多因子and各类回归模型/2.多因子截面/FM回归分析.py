import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy import stats
import warnings
import os
warnings.filterwarnings('ignore')

# 设置绘图风格 - 绘图使用英文
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 加载数据
# ============================================================

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

print("="*70)
print("路径诊断")
print("="*70)
print(f"脚本所在目录: {script_dir}")
print(f"当前工作目录: {os.getcwd()}")

os.chdir(script_dir)
print(f"切换后工作目录: {os.getcwd()}")

file_path = '../../stocks_data.csv'
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("="*70)
print("数据加载完成")
print("="*70)
print(f"数据形状: {df.shape}")
print(f"股票数量: {df['ts_code'].nunique()}")
print(f"日期范围: {df['trade_date'].min()} 至 {df['trade_date'].max()}")

# 转换日期格式
df['trade_date'] = pd.to_datetime(df['trade_date'])
df = df.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)

# 处理重复列名
if 'close' in df.columns:
    close_cols = [col for col in df.columns if col == 'close']
    if len(close_cols) > 1:
        df = df.loc[:, ~df.columns.duplicated()]

# ============================================================
# 2. 因子计算函数
# ============================================================
def calculate_factors(df):
    df_copy = df.copy()
    
    for stock in df_copy['ts_code'].unique():
        mask = df_copy['ts_code'] == stock
        idx = df_copy[mask].index
        
        # 计算前收盘价
        df_copy.loc[idx, 'pre_close'] = df_copy.loc[idx, 'close'] / (1 + df_copy.loc[idx, 'pct_chg'] / 100)
        
        # 收益率因子
        df_copy.loc[idx, 'daily_return'] = df_copy.loc[idx, 'pct_chg'] / 100
        df_copy.loc[idx, 'log_return'] = np.log(df_copy.loc[idx, 'close'] / df_copy.loc[idx, 'pre_close'])
        df_copy.loc[idx, 'cum_return'] = df_copy.loc[idx, 'close'] / df_copy.loc[idx, 'close'].iloc[0] - 1
        
        # 动量因子
        for period in [5, 10, 20, 30, 60, 120, 250]:
            df_copy.loc[idx, f'mtm_{period}d'] = df_copy.loc[idx, 'close'].pct_change(period)
        
        # 波动率因子
        for period in [5, 10, 20, 30, 60]:
            df_copy.loc[idx, f'volatility_{period}d'] = df_copy.loc[idx, 'daily_return'].rolling(period).std()
        df_copy.loc[idx, 'volatility_annual'] = df_copy.loc[idx, 'volatility_20d'] * np.sqrt(252)
        
        # 移动平均线
        for period in [5, 10, 20, 30, 60, 120, 250]:
            df_copy.loc[idx, f'ma_{period}'] = df_copy.loc[idx, 'close'].rolling(period).mean()
        
        # 价格位置因子
        for period in [20, 60, 120]:
            df_copy.loc[idx, f'high_{period}'] = df_copy.loc[idx, 'high'].rolling(period).max()
            df_copy.loc[idx, f'low_{period}'] = df_copy.loc[idx, 'low'].rolling(period).min()
            df_copy.loc[idx, f'pct_from_high_{period}'] = (df_copy.loc[idx, 'close'] - df_copy.loc[idx, f'high_{period}']) / df_copy.loc[idx, f'high_{period}']
            df_copy.loc[idx, f'pct_from_low_{period}'] = (df_copy.loc[idx, 'close'] - df_copy.loc[idx, f'low_{period}']) / df_copy.loc[idx, f'low_{period}']
        
        # 技术指标
        df_copy.loc[idx, 'pct_from_ma_20'] = df_copy.loc[idx, 'close'] / df_copy.loc[idx, 'ma_20'] - 1
        df_copy.loc[idx, 'pct_from_ma_60'] = df_copy.loc[idx, 'close'] / df_copy.loc[idx, 'ma_60'] - 1
        
        # 成交量因子
        for period in [5, 10, 20]:
            df_copy.loc[idx, f'volume_ma_{period}'] = df_copy.loc[idx, 'vol'].rolling(period).mean()
        df_copy.loc[idx, 'volume_ratio'] = df_copy.loc[idx, 'vol'] / df_copy.loc[idx, 'volume_ma_20']
        
        # 价格相关
        df_copy.loc[idx, 'amplitude'] = (df_copy.loc[idx, 'high'] - df_copy.loc[idx, 'low']) / df_copy.loc[idx, 'pre_close']
        df_copy.loc[idx, 'tr'] = np.maximum(
            df_copy.loc[idx, 'high'] - df_copy.loc[idx, 'low'],
            np.maximum(
                np.abs(df_copy.loc[idx, 'high'] - df_copy.loc[idx, 'pre_close']),
                np.abs(df_copy.loc[idx, 'low'] - df_copy.loc[idx, 'pre_close'])
            )
        )
        df_copy.loc[idx, 'atr_14'] = df_copy.loc[idx, 'tr'].rolling(14).mean()
        
        # 涨跌停标记
        df_copy.loc[idx, 'is_limit_up'] = df_copy.loc[idx, 'pct_chg'] >= 9.9
        df_copy.loc[idx, 'is_limit_down'] = df_copy.loc[idx, 'pct_chg'] <= -9.9
        df_copy.loc[idx, 'is_outlier'] = df_copy.loc[idx, 'pct_chg'].abs() > 15
    
    return df_copy

print("\n开始计算因子...")
df_with_factors = calculate_factors(df)
print(f"因子计算完成，数据形状: {df_with_factors.shape}")

# ============================================================
# 3. 定义因子列
# ============================================================
factor_cols = [
    'daily_return', 'log_return', 'cum_return',
    'mtm_5d', 'mtm_10d', 'mtm_20d', 'mtm_30d', 'mtm_60d', 'mtm_120d', 'mtm_250d',
    'volatility_5d', 'volatility_10d', 'volatility_20d', 'volatility_30d', 'volatility_60d', 'volatility_annual',
    'pct_from_high_20', 'pct_from_low_20', 'pct_from_high_60', 'pct_from_low_60',
    'pct_from_high_120', 'pct_from_low_120',
    'pct_from_ma_20', 'pct_from_ma_60',
    'volume_ratio',
    'amplitude', 'atr_14',
]

existing_factor_cols = [col for col in factor_cols if col in df_with_factors.columns]
print(f"可用因子数量: {len(existing_factor_cols)}")

# ============================================================
# 4. 构建行业和市值代理变量
# ============================================================
def get_industry(ts_code):
    if pd.isna(ts_code):
        return 'unknown'
    code = str(ts_code).split('.')[0]
    if len(code) < 3:
        return 'unknown'
    prefix = code[:3]
    industry_map = {
        '002': 'SME_Board', '300': 'ChiNext', '688': 'STAR_Market',
        '600': 'Main_Board', '601': 'Main_Board', '603': 'Main_Board',
        '000': 'Main_Board', '001': 'Main_Board',
    }
    return industry_map.get(prefix, 'Other')

df_with_factors['industry'] = df_with_factors['ts_code'].apply(get_industry)
df_with_factors['market_cap_proxy'] = df_with_factors['close'] * df_with_factors['vol']

print(f"\n行业分布:")
print(df_with_factors['industry'].value_counts())

# ============================================================
# 5. 因子预处理：MAD去极值 + 标准化
# ============================================================
def mad_winsorize(series, n=5):
    if len(series.dropna()) < 2:
        return series
    median = series.median()
    mad = np.median(np.abs(series - median))
    if mad == 0:
        return series
    return series.clip(median - n*mad, median + n*mad)

def standardize(series):
    if len(series.dropna()) < 2:
        return series
    mean = series.mean()
    std = series.std()
    if std == 0:
        return series * 0
    return (series - mean) / std

print("\n" + "="*70)
print("因子预处理：MAD去极值 + 标准化")
print("="*70)

df_processed = df_with_factors.copy()

for col in existing_factor_cols:
    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
    df_processed[col] = mad_winsorize(df_processed[col], n=5)
    df_processed[col] = standardize(df_processed[col])

print(f"预处理完成，处理了 {len(existing_factor_cols)} 个因子")

# ============================================================
# 6. 行业+市值中性化
# ============================================================
def neutralize_factor(df, factor_col, industry_col='industry', size_col='market_cap_proxy'):
    factor = df[factor_col].copy()
    industry = df[industry_col]
    ln_size = np.log(df[size_col].clip(lower=1e-10))
    
    valid_mask = ~(factor.isna() | industry.isna() | ln_size.isna())
    valid_idx = valid_mask[valid_mask].index
    
    if len(valid_idx) < 10:
        return factor
    
    industry_dummies = pd.get_dummies(industry.loc[valid_idx], prefix='ind')
    X = np.column_stack([industry_dummies.values, ln_size.loc[valid_idx].values])
    y = factor.loc[valid_idx].values
    
    model = LinearRegression(fit_intercept=False)
    model.fit(X, y)
    
    residual = pd.Series(index=factor.index, dtype=float)
    residual.loc[valid_idx] = y - model.predict(X)
    
    return residual

print("\n" + "="*70)
print("因子中性化处理")
print("="*70)

neutralized_cols = []
for col in existing_factor_cols:
    try:
        neutralized = neutralize_factor(df_processed, col)
        neutral_col = f'{col}_neutral'
        df_processed[neutral_col] = neutralized
        df_processed[neutral_col] = standardize(df_processed[neutral_col])
        neutralized_cols.append(neutral_col)
    except Exception as e:
        print(f"  处理 {col} 时出错: {e}")

print(f"中性化完成，共 {len(neutralized_cols)} 个中性化因子")

# ============================================================
# 7. 计算未来收益率（标签）
# ============================================================
def compute_forward_returns(df, periods=[1, 5, 10, 20]):
    df_copy = df.copy()
    for period in periods:
        df_copy[f'forward_return_{period}d'] = df_copy.groupby('ts_code')['daily_return'].transform(
            lambda x: x.shift(-period)
        )
    return df_copy

df_processed = compute_forward_returns(df_processed, periods=[1, 5, 10, 20])
print(f"\n未来收益率标签计算完成")

# ============================================================
# 8. 保存预处理后的数据（保存到当前目录）
# ============================================================
output_path = '../../stocks_data_processed.csv'
df_processed.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n✅ 预处理数据已保存: {output_path}")

# ============================================================
# 9. Fama-MacBeth回归
# ============================================================
class FamaMacBeth:
    def __init__(self, factors, returns_col, intercept=True):
        self.factors = factors
        self.returns_col = returns_col
        self.intercept = intercept
    
    def fit(self, df, date_col='trade_date', min_obs=3):
        dates = df[date_col].unique()
        dates = np.sort(dates)
        
        self.coefficients = []
        self.r_squared = []
        self.adj_r_squared = []
        self.n_obs = []
        self.dates_used = []
        
        print(f"\n开始Fama-MacBeth回归...")
        print(f"总期数: {len(dates)}")
        print(f"因子数量: {len(self.factors)}")
        print(f"收益率列: {self.returns_col}")
        print("-"*70)
        
        if self.intercept:
            self.factor_names = ['Intercept'] + self.factors
        else:
            self.factor_names = self.factors
        
        skipped = 0
        for i, date in enumerate(dates):
            period_data = df[df[date_col] == date].copy()
            period_data = period_data.dropna(subset=self.factors + [self.returns_col])
            
            if len(period_data) < min_obs:
                skipped += 1
                continue
            
            X = period_data[self.factors].values
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            y = period_data[self.returns_col].values
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            
            if np.std(y) < 1e-10:
                skipped += 1
                continue
            
            for j in range(X.shape[1]):
                if X[:, j].std() > 1e-10:
                    X[:, j] = (X[:, j] - X[:, j].mean()) / X[:, j].std()
            
            if self.intercept:
                X = np.column_stack([np.ones(len(X)), X])
            
            try:
                model = LinearRegression(fit_intercept=False)
                model.fit(X, y)
                
                self.coefficients.append(model.coef_)
                self.r_squared.append(model.score(X, y))
                
                n = len(y)
                p = X.shape[1]
                adj_r2 = 1 - (1 - model.score(X, y)) * (n - 1) / (n - p - 1) if n > p + 1 else model.score(X, y)
                self.adj_r_squared.append(adj_r2)
                self.n_obs.append(n)
                self.dates_used.append(date)
            except:
                skipped += 1
                continue
        
        self.coefficients = np.array(self.coefficients)
        self.dates_used = np.array(self.dates_used)
        self.r_squared = np.array(self.r_squared)
        self.adj_r_squared = np.array(self.adj_r_squared)
        self.n_obs = np.array(self.n_obs)
        
        if len(self.coefficients) == 0:
            raise ValueError("没有有效的回归结果")
        
        self._compute_stats()
        print(f"\n✅ 回归完成！有效期数: {len(self.dates_used)}，跳过期数: {skipped}")
        return self
    
    def _compute_stats(self):
        n_periods = len(self.coefficients)
        n_factors = self.coefficients.shape[1]
        
        self.mean_coef = np.mean(self.coefficients, axis=0)
        self.std_coef = np.std(self.coefficients, axis=0, ddof=1)
        self.se_coef = self.std_coef / np.sqrt(n_periods)
        
        self.t_stats = np.zeros(n_factors)
        self.p_values = np.zeros(n_factors)
        
        for i in range(n_factors):
            if self.se_coef[i] > 1e-10:
                self.t_stats[i] = self.mean_coef[i] / self.se_coef[i]
            df_t = n_periods - 1
            if df_t > 0:
                self.p_values[i] = 2 * (1 - stats.t.cdf(np.abs(self.t_stats[i]), df_t))
            else:
                self.p_values[i] = 1.0
        
        self.significance = []
        for p in self.p_values:
            if p < 0.01:
                self.significance.append('***')
            elif p < 0.05:
                self.significance.append('**')
            elif p < 0.1:
                self.significance.append('*')
            else:
                self.significance.append('')
        
        self.mean_r2 = np.mean(self.r_squared)
        self.mean_adj_r2 = np.mean(self.adj_r_squared)
    
    def summary(self):
        print("\n" + "="*80)
        print("Fama-MacBeth 回归结果摘要")
        print("="*80)
        print(f"收益率列: {self.returns_col}")
        print(f"回归期数: {len(self.dates_used)}")
        print(f"平均观测数/期: {np.mean(self.n_obs):.0f}")
        print(f"平均R²: {self.mean_r2:.4f}")
        print(f"平均调整R²: {self.mean_adj_r2:.4f}")
        print("-"*80)
        print(f"{'因子':<20} {'系数均值':>12} {'标准误':>12} {'t统计量':>12} {'p值':>12} {'显著性':>8}")
        print("-"*80)
        for i, name in enumerate(self.factor_names):
            print(f"{name:<20} {self.mean_coef[i]:>12.6f} {self.se_coef[i]:>12.6f} "
                  f"{self.t_stats[i]:>12.4f} {self.p_values[i]:>12.4f} {self.significance[i]:>8}")
        print("-"*80)
        return self
    
    def get_coefficients_series(self):
        """获取各期回归系数时间序列"""
        coef_dict = {}
        for i, name in enumerate(self.factor_names):
            coef_dict[name] = self.coefficients[:, i]
        return pd.DataFrame(coef_dict, index=self.dates_used)

# ============================================================
# 10. 执行FM回归
# ============================================================
selected_factors = [
    'mtm_5d_neutral', 'mtm_20d_neutral', 'mtm_60d_neutral',
    'volatility_20d_neutral', 'volatility_60d_neutral',
    'pct_from_high_20_neutral', 'pct_from_low_20_neutral',
    'pct_from_ma_20_neutral', 'pct_from_ma_60_neutral',
    'volume_ratio_neutral', 'amplitude_neutral', 'atr_14_neutral'
]

existing_selected = [f for f in selected_factors if f in df_processed.columns]
print(f"\n用于回归的因子: {existing_selected}")

reg_cols = ['trade_date', 'ts_code'] + existing_selected + ['forward_return_1d']
reg_data = df_processed[reg_cols].copy().dropna()
print(f"回归数据量: {len(reg_data)}")

# 执行FM回归
try:
    fm_model = FamaMacBeth(
        factors=existing_selected,
        returns_col='forward_return_1d',
        intercept=True
    )
    fm_model.fit(reg_data, min_obs=3)
    fm_model.summary()
    
    # 保存回归系数时间序列
    coef_ts = fm_model.get_coefficients_series()
    coef_ts.to_csv('FM回归系数时间序列.csv', encoding='utf-8-sig')
    print(f"\n✅ 回归系数时间序列已保存: FM回归系数时间序列.csv")
    print(f"   形状: {coef_ts.shape}")
    print(f"   列名: {coef_ts.columns.tolist()}")
    
except Exception as e:
    print(f"\n❌ FM回归失败: {e}")
    print("\n尝试使用简化因子...")
    simple_factors = ['mtm_20d_neutral', 'volatility_20d_neutral', 'volume_ratio_neutral']
    simple_factors = [f for f in simple_factors if f in df_processed.columns]
    
    reg_data_simple = df_processed[['trade_date', 'ts_code'] + simple_factors + ['forward_return_1d']].copy().dropna()
    
    fm_model_simple = FamaMacBeth(
        factors=simple_factors,
        returns_col='forward_return_1d',
        intercept=True
    )
    fm_model_simple.fit(reg_data_simple, min_obs=3)
    fm_model_simple.summary()
    
    # 保存简化版回归系数
    coef_ts = fm_model_simple.get_coefficients_series()
    coef_ts.to_csv('FM回归系数时间序列.csv', encoding='utf-8-sig')
    print(f"\n✅ 回归系数时间序列已保存: FM回归系数时间序列.csv")

# ============================================================
# 11. 多期收益率FM回归
# ============================================================
print("\n" + "="*70)
print("多期收益率FM回归")
print("="*70)

def run_multi_period_fm(df, factors, periods=[1, 5, 10, 20], min_obs=3):
    results = {}
    for period in periods:
        return_col = f'forward_return_{period}d'
        if return_col not in df.columns:
            continue
        
        print(f"\n执行 {return_col} 回归...")
        reg_cols = ['trade_date', 'ts_code'] + factors + [return_col]
        reg_data = df[reg_cols].copy().dropna()
        
        if len(reg_data) < 100:
            print(f"  数据量不足，跳过")
            continue
        
        try:
            model = FamaMacBeth(factors=factors, returns_col=return_col, intercept=True)
            model.fit(reg_data, min_obs=min_obs)
            results[period] = model
        except Exception as e:
            print(f"  {return_col} 回归失败: {e}")
    
    return results

# 使用与主回归相同的因子
factors_to_use = existing_selected if len(existing_selected) > 0 else simple_factors

multi_results = run_multi_period_fm(df_processed, factors_to_use, periods=[1, 5, 10, 20])

# 对比结果
if len(multi_results) > 0:
    print("\n" + "="*80)
    print("多期收益率FM回归结果对比")
    print("="*80)
    
    first_model = list(multi_results.values())[0]
    factor_names = first_model.factor_names
    
    comp_data = []
    for period, model in multi_results.items():
        row = {'周期': f'{period}日'}
        for i, name in enumerate(factor_names):
            row[f'{name}_系数'] = model.mean_coef[i]
            row[f'{name}_t值'] = model.t_stats[i]
            row[f'{name}_p值'] = model.p_values[i]
        row['平均R²'] = model.mean_r2
        row['期数'] = len(model.dates_used)
        row['平均观测数'] = int(np.mean(model.n_obs))
        comp_data.append(row)
    
    comp_df = pd.DataFrame(comp_data)
    
    print("\n【系数对比】")
    print("-"*80)
    coef_cols = ['周期'] + [f'{name}_系数' for name in factor_names]
    print(comp_df[coef_cols].round(6).to_string(index=False))
    
    print("\n【t统计量对比】")
    print("-"*80)
    t_cols = ['周期'] + [f'{name}_t值' for name in factor_names]
    print(comp_df[t_cols].round(4).to_string(index=False))
    
    # 保存多期对比结果
    comp_df.to_csv('FM多期回归对比结果.csv', index=False, encoding='utf-8-sig')
    print(f"\n✅ 多期回归对比结果已保存: FM多期回归对比结果.csv")

# ============================================================
# 12. 绘制回归系数时间序列图
# ============================================================
def plot_coefficient_series(coef_ts, save_path=None):
    """绘制回归系数时间序列"""
    n_factors = len(coef_ts.columns)
    n_cols = min(4, n_factors)
    n_rows = (n_factors + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
    if n_factors == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, col in enumerate(coef_ts.columns):
        ax = axes[i]
        ax.plot(coef_ts.index, coef_ts[col], linewidth=1, color='steelblue')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.axhline(y=coef_ts[col].mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f'Mean: {coef_ts[col].mean():.4f}')
        ax.set_title(f'{col}', fontsize=10)
        ax.set_xlabel('Date')
        ax.set_ylabel('Coefficient')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✅ 系数时间序列图已保存: {save_path}")
    
    plt.show()
    return fig

# 绘制系数时间序列图
if 'coef_ts' in locals() and len(coef_ts) > 0:
    plot_coefficient_series(coef_ts, save_path='FM回归系数时间序列.png')

print("\n" + "="*70)
print("全部处理完成！")
print("="*70)
print("\n输出文件清单:")
print("  1. stocks_data_processed.csv - 预处理后的完整数据")
print("  2. FM回归系数时间序列.csv - 各期回归系数时间序列")
print("  3. FM多期回归对比结果.csv - 多期收益率回归对比")
print("  4. FM回归系数时间序列.png - 系数时间序列可视化")