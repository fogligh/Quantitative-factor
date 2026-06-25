import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')
import os

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 加载原始数据
# ============================================================
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

os.chdir(script_dir)

print("="*80)
print("自建技术因子计算、检验与评价报告")
print("="*80)
print(f"工作目录: {os.getcwd()}")

# 加载原始数据
file_path = '../stocks_data.csv'
df = pd.read_csv(file_path, encoding='utf-8-sig')

df['trade_date'] = pd.to_datetime(df['trade_date'])
df = df.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)

print(f"\n原始数据形状: {df.shape}")
print(f"股票数量: {df['ts_code'].nunique()}")
print(f"日期范围: {df['trade_date'].min()} 至 {df['trade_date'].max()}")

# ============================================================
# 2. 自建技术因子计算（修复版：避免使用 'open' 变量名）
# ============================================================
print("\n" + "="*80)
print("自建技术因子计算")
print("="*80)

def calculate_custom_factors(df):
    """
    计算8个自建技术因子
    修复：使用 open_price 替代 open
    """
    df_copy = df.copy()
    
    # 按股票分组计算
    for stock in df_copy['ts_code'].unique():
        mask = df_copy['ts_code'] == stock
        idx = df_copy[mask].index
        
        # 获取数据
        close = df_copy.loc[idx, 'close'].values
        high = df_copy.loc[idx, 'high'].values
        low = df_copy.loc[idx, 'low'].values
        open_price = df_copy.loc[idx, 'open'].values  # 使用 open_price
        volume = df_copy.loc[idx, 'vol'].values
        
        # 转为Series
        close_s = df_copy.loc[idx, 'close']
        high_s = df_copy.loc[idx, 'high']
        low_s = df_copy.loc[idx, 'low']
        open_s = df_copy.loc[idx, 'open']
        volume_s = df_copy.loc[idx, 'vol']
        
        n = len(idx)
        
        # 预分配数组
        factor1 = np.full(n, np.nan)
        factor2 = np.full(n, np.nan)
        factor3 = np.full(n, np.nan)
        factor4 = np.full(n, np.nan)
        factor5 = np.full(n, np.nan)
        factor6 = np.full(n, np.nan)
        factor7 = np.full(n, np.nan)
        factor8 = np.full(n, np.nan)
        
        for i in range(n):
            # 需要至少20个数据点
            if i < 20:
                continue
            
            # ---- 因子1: TS_RANK(DELTA(LOG(volume), 1)) ----
            if i >= 1 and volume[i] > 0 and volume[i-1] > 0:
                delta_log_vol = np.log(volume[i]) - np.log(volume[i-1])
                window_delta = []
                for j in range(max(0, i-19), i+1):
                    if j >= 1 and volume[j] > 0 and volume[j-1] > 0:
                        window_delta.append(np.log(volume[j]) - np.log(volume[j-1]))
                    else:
                        window_delta.append(np.nan)
                window_delta = np.array(window_delta)
                valid = ~np.isnan(window_delta)
                if valid.sum() > 0:
                    current_val = delta_log_vol
                    pct_rank = (window_delta[valid] <= current_val).sum() / valid.sum()
                    factor1[i] = pct_rank * 100
                else:
                    factor1[i] = np.nan
        
        # ---- 因子2: SIGN(DELTA(close, 7)) * (1 + TS_RANK(DELTA(volume, 1))) ----
        for i in range(n):
            if i < 20:
                continue
            if i >= 7:
                sign_close = np.sign(close[i] - close[i-7])
            else:
                sign_close = 0
            
            window_delta_vol = []
            for j in range(max(0, i-19), i+1):
                if j >= 1 and volume[j] > 0 and volume[j-1] > 0:
                    window_delta_vol.append(np.log(volume[j]) - np.log(volume[j-1]))
                else:
                    window_delta_vol.append(np.nan)
            window_delta_vol = np.array(window_delta_vol)
            valid = ~np.isnan(window_delta_vol)
            if valid.sum() > 0 and i >= 1 and volume[i] > 0 and volume[i-1] > 0:
                current_delta = np.log(volume[i]) - np.log(volume[i-1])
                pct_rank = (window_delta_vol[valid] <= current_delta).sum() / valid.sum()
                factor2[i] = sign_close * (1 + pct_rank)
            else:
                factor2[i] = np.nan
        
        # ---- 因子3: ((close - TS_MIN(low, 5)) / (TS_MAX(high, 5) - TS_MIN(low, 5))) * 100 ----
        for i in range(n):
            if i < 4:
                continue
            window_high_5 = high_s.iloc[max(0, i-4):i+1].max()
            window_low_5 = low_s.iloc[max(0, i-4):i+1].min()
            if window_high_5 != window_low_5:
                factor3[i] = ((close[i] - window_low_5) / (window_high_5 - window_low_5)) * 100
            else:
                factor3[i] = 50
        
        # ---- 因子4: TS_RANK(close - TS_MEAN(close, 10)) ----
        for i in range(n):
            if i < 9:
                continue
            window_close = close_s.iloc[max(0, i-9):i+1]
            mean_close = window_close.mean()
            deviation = close[i] - mean_close
            
            window_deviations = []
            for j in range(max(0, i-19), i+1):
                if j >= 9:
                    wc = close_s.iloc[max(0, j-9):j+1]
                    wm = wc.mean()
                    window_deviations.append(close_s.iloc[j] - wm)
                else:
                    window_deviations.append(np.nan)
            window_deviations = np.array(window_deviations)
            valid = ~np.isnan(window_deviations)
            if valid.sum() > 0:
                pct_rank = (window_deviations[valid] <= deviation).sum() / valid.sum()
                factor4[i] = pct_rank * 100
            else:
                factor4[i] = np.nan
        
        # ---- 因子5: TS_RANK(volume / TS_MEAN(volume, 20)) ----
        for i in range(n):
            if i < 19:
                continue
            window_vol = volume_s.iloc[max(0, i-19):i+1]
            mean_vol = window_vol.mean()
            if mean_vol > 0:
                ratio = volume[i] / mean_vol
                window_ratios = []
                for j in range(max(0, i-19), i+1):
                    wv = volume_s.iloc[max(0, j-19):j+1]
                    wm = wv.mean()
                    if wm > 0:
                        window_ratios.append(volume_s.iloc[j] / wm)
                    else:
                        window_ratios.append(np.nan)
                window_ratios = np.array(window_ratios)
                valid = ~np.isnan(window_ratios)
                if valid.sum() > 0:
                    pct_rank = (window_ratios[valid] <= ratio).sum() / valid.sum()
                    factor5[i] = pct_rank * 100
                else:
                    factor5[i] = np.nan
            else:
                factor5[i] = np.nan
        
        # ---- 因子6: TS_RANK(open - TS_MEAN(open, 10)) * TS_RANK(volume / TS_MEAN(volume, 20)) ----
        for i in range(n):
            if i < 19:
                continue
            # TS_RANK(open - TS_MEAN(open, 10))
            if i >= 9:
                window_open = open_s.iloc[max(0, i-9):i+1]
                mean_open = window_open.mean()
                open_dev = open_price[i] - mean_open  # 使用 open_price
                
                window_open_devs = []
                for j in range(max(0, i-19), i+1):
                    if j >= 9:
                        wo = open_s.iloc[max(0, j-9):j+1]
                        wm = wo.mean()
                        window_open_devs.append(open_s.iloc[j] - wm)
                    else:
                        window_open_devs.append(np.nan)
                window_open_devs = np.array(window_open_devs)
                valid1 = ~np.isnan(window_open_devs)
                if valid1.sum() > 0:
                    pct_rank_open = (window_open_devs[valid1] <= open_dev).sum() / valid1.sum()
                else:
                    pct_rank_open = 0.5
            else:
                pct_rank_open = 0.5
            
            # TS_RANK(volume / TS_MEAN(volume, 20))
            window_vol = volume_s.iloc[max(0, i-19):i+1]
            mean_vol = window_vol.mean()
            if mean_vol > 0:
                ratio = volume[i] / mean_vol
                window_ratios = []
                for j in range(max(0, i-19), i+1):
                    wv = volume_s.iloc[max(0, j-19):j+1]
                    wm = wv.mean()
                    if wm > 0:
                        window_ratios.append(volume_s.iloc[j] / wm)
                    else:
                        window_ratios.append(np.nan)
                window_ratios = np.array(window_ratios)
                valid2 = ~np.isnan(window_ratios)
                if valid2.sum() > 0:
                    pct_rank_vol = (window_ratios[valid2] <= ratio).sum() / valid2.sum()
                else:
                    pct_rank_vol = 0.5
            else:
                pct_rank_vol = 0.5
            
            factor6[i] = pct_rank_open * pct_rank_vol
        
        # ---- 因子7: SIGN(TS_DELTA(close, 7)) * (1 - TS_RANK(TS_DELTA(volume, 1))) ----
        for i in range(n):
            if i < 20:
                continue
            if i >= 7:
                sign_close = np.sign(close[i] - close[i-7])
            else:
                sign_close = 0
            
            window_delta_vol = []
            for j in range(max(0, i-19), i+1):
                if j >= 1 and volume[j] > 0 and volume[j-1] > 0:
                    window_delta_vol.append(np.log(volume[j]) - np.log(volume[j-1]))
                else:
                    window_delta_vol.append(np.nan)
            window_delta_vol = np.array(window_delta_vol)
            valid = ~np.isnan(window_delta_vol)
            if valid.sum() > 0 and i >= 1 and volume[i] > 0 and volume[i-1] > 0:
                current_delta = np.log(volume[i]) - np.log(volume[i-1])
                pct_rank = (window_delta_vol[valid] <= current_delta).sum() / valid.sum()
                factor7[i] = sign_close * (1 - pct_rank)
            else:
                factor7[i] = np.nan
        
        # ---- 因子8: TS_RANK((high + low) / 2) - TS_RANK(close) ----
        for i in range(n):
            if i < 19:
                continue
            hl_avg = (high[i] + low[i]) / 2
            
            # TS_RANK((high+low)/2)
            window_hl = []
            for j in range(max(0, i-19), i+1):
                window_hl.append((high_s.iloc[j] + low_s.iloc[j]) / 2)
            window_hl = np.array(window_hl)
            if len(window_hl) > 0:
                rank_hl = stats.rankdata(window_hl)[-1] / len(window_hl)
            else:
                rank_hl = 0.5
            
            # TS_RANK(close)
            window_close_rank = close_s.iloc[max(0, i-19):i+1].values
            if len(window_close_rank) > 0:
                rank_close = stats.rankdata(window_close_rank)[-1] / len(window_close_rank)
            else:
                rank_close = 0.5
            
            factor8[i] = rank_hl - rank_close
        
        # 赋值回DataFrame
        df_copy.loc[idx, 'F1_rank_delta_log_vol'] = factor1
        df_copy.loc[idx, 'F2_sign_delta_close'] = factor2
        df_copy.loc[idx, 'F3_close_min_low_ratio'] = factor3
        df_copy.loc[idx, 'F4_rank_close_min_ma'] = factor4
        df_copy.loc[idx, 'F5_rank_vol_ratio'] = factor5
        df_copy.loc[idx, 'F6_rank_open_dev'] = factor6
        df_copy.loc[idx, 'F7_sign_delta_close'] = factor7
        df_copy.loc[idx, 'F8_rank_hl_avg'] = factor8
    
    return df_copy

print("计算自建技术因子...")
df_with_factors = calculate_custom_factors(df)
print(f"因子计算完成，数据形状: {df_with_factors.shape}")

# ============================================================
# 3. 因子列表定义与检查
# ============================================================
factor_cols = [
    'F1_rank_delta_log_vol',
    'F2_sign_delta_close',
    'F3_close_min_low_ratio',
    'F4_rank_close_min_ma',
    'F5_rank_vol_ratio',
    'F6_rank_open_dev',
    'F7_sign_delta_close',
    'F8_rank_hl_avg'
]

# 检查因子是否都计算成功
existing_factors = [col for col in factor_cols if col in df_with_factors.columns]
print(f"\n成功计算的因子: {existing_factors}")

# 查看因子统计
print("\n因子统计描述:")
for col in existing_factors:
    valid_data = df_with_factors[col].dropna()
    if len(valid_data) > 0:
        print(f"  {col}: 有效值{len(valid_data)}条, 均值={valid_data.mean():.4f}, 标准差={valid_data.std():.4f}")

# ============================================================
# 4. 因子预处理：空值处理、去极值、标准化
# ============================================================
print("\n" + "="*80)
print("因子预处理")
print("="*80)

def mad_winsorize(series, n=5):
    """MAD中位数去极值"""
    if len(series.dropna()) < 2:
        return series
    median = series.median()
    mad = np.median(np.abs(series - median))
    if mad == 0:
        return series
    return series.clip(median - n*mad, median + n*mad)

def standardize(series):
    """Z-score标准化"""
    if len(series.dropna()) < 2:
        return series
    mean = series.mean()
    std = series.std()
    if std == 0:
        return series * 0
    return (series - mean) / std

def fill_missing(series, method='median'):
    """空值填充"""
    if method == 'median':
        fill_val = series.median()
    elif method == 'mean':
        fill_val = series.mean()
    elif method == 'forward':
        return series.fillna(method='ffill')
    else:
        fill_val = 0
    return series.fillna(fill_val)

df_processed = df_with_factors.copy()

# 4.1 计算daily_return
df_processed['daily_return'] = df_processed['pct_chg'] / 100

# 4.2 计算未来收益率
for period in [1, 5, 10, 20]:
    df_processed[f'forward_return_{period}d'] = df_processed.groupby('ts_code')['daily_return'].transform(
        lambda x: x.shift(-period)
    )

# 4.3 因子预处理
print("\n因子预处理步骤:")
for col in existing_factors:
    missing_pct = df_processed[col].isna().mean() * 100
    print(f"  {col}: 缺失率 {missing_pct:.2f}%")
    
    # 空值填充
    df_processed[col] = fill_missing(df_processed[col], method='median')
    
    # MAD去极值
    df_processed[col] = mad_winsorize(df_processed[col], n=5)
    
    # 标准化
    df_processed[col] = standardize(df_processed[col])

print(f"\n预处理完成，处理了 {len(existing_factors)} 个因子")

# 保存预处理后的数据
df_processed.to_csv('自建因子_预处理后.csv', index=False, encoding='utf-8-sig')
print(f"✅ 预处理数据已保存: 自建因子_预处理后.csv")

print("\n" + "="*80)
print("预处理后的因子统计:")
print("="*80)
for col in existing_factors:
    valid_data = df_processed[col].dropna()
    if len(valid_data) > 0:
        print(f"  {col}: 均值={valid_data.mean():.6f}, 标准差={valid_data.std():.6f}, "
              f"范围=[{valid_data.min():.4f}, {valid_data.max():.4f}]")

# ============================================================
# 5. 因子IC分析
# ============================================================
print("\n" + "="*80)
print("因子IC分析")
print("="*80)

ic_results = []
for factor in existing_factors:
    ic_list = []
    for date in df_processed['trade_date'].unique():
        period_data = df_processed[df_processed['trade_date'] == date]
        period_data = period_data.dropna(subset=[factor, 'forward_return_1d'])
        if len(period_data) > 2:
            ic = period_data[factor].corr(period_data['forward_return_1d'], method='spearman')
            if not np.isnan(ic):
                ic_list.append(ic)
    
    if len(ic_list) > 0:
        ic_series = pd.Series(ic_list)
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        ic_ir = ic_mean / (ic_std + 1e-10)
        ic_pos_ratio = (ic_series > 0).mean()
        ic_autocorr = ic_series.autocorr(lag=1) if len(ic_series) > 1 else 0
        
        ic_results.append({
            '因子': factor,
            'IC均值': ic_mean,
            'IC标准差': ic_std,
            'IC_IR': ic_ir,
            '正比例': ic_pos_ratio,
            'IC自相关': ic_autocorr,
            '样本期数': len(ic_series)
        })

ic_df = pd.DataFrame(ic_results).sort_values('IC均值', ascending=False)
print("\n因子IC统计:")
print("-"*90)
print(ic_df.round(4).to_string(index=False))

# ============================================================
# 6. 分层收益分析
# ============================================================
print("\n" + "="*80)
print("分层收益分析")
print("="*80)

n_groups = 5
group_results = []

for factor in existing_factors:
    for date in df_processed['trade_date'].unique():
        period_data = df_processed[df_processed['trade_date'] == date].copy()
        period_data = period_data.dropna(subset=[factor, 'forward_return_1d'])
        
        if len(period_data) < 5:
            continue
        
        # 按因子值分组
        try:
            period_data['group'] = pd.qcut(period_data[factor], q=n_groups, labels=False, duplicates='drop')
            group_ret = period_data.groupby('group')['forward_return_1d'].mean()
            for g, ret in group_ret.items():
                group_results.append({
                    '因子': factor,
                    '日期': date,
                    '分组': g,
                    '收益': ret
                })
        except:
            continue

group_df = pd.DataFrame(group_results)

# 计算单调性
monotonicity_results = []
for factor in existing_factors:
    factor_data = group_df[group_df['因子'] == factor]
    if len(factor_data) == 0:
        continue
    
    pivot = factor_data.pivot_table(index='日期', columns='分组', values='收益').dropna()
    if pivot.shape[1] < n_groups:
        continue
    
    # 计算单调性指标
    # 1. 最高组-最低组收益差
    top_bottom_diff = (pivot[n_groups-1] - pivot[0]).mean()
    
    # 2. 秩相关系数
    daily_corrs = []
    for date in pivot.index:
        row = pivot.loc[date].values
        if len(row) >= 2:
            corr = stats.spearmanr(range(len(row)), row)[0]
            if not np.isnan(corr):
                daily_corrs.append(corr)
    avg_corr = np.mean(daily_corrs) if daily_corrs else 0
    
    # 3. 单调性得分
    mono_count = 0
    total_count = 0
    for date in pivot.index:
        row = pivot.loc[date].values
        for i in range(len(row)-1):
            if row[i+1] > row[i]:
                mono_count += 1
            total_count += 1
    mono_score = mono_count / total_count if total_count > 0 else 0
    
    # 各组平均收益
    group_means = pivot.mean()
    
    monotonicity_results.append({
        '因子': factor,
        '分组1_收益': group_means[0] if 0 in group_means.index else 0,
        '分组2_收益': group_means[1] if 1 in group_means.index else 0,
        '分组3_收益': group_means[2] if 2 in group_means.index else 0,
        '分组4_收益': group_means[3] if 3 in group_means.index else 0,
        '分组5_收益': group_means[4] if 4 in group_means.index else 0,
        '最高-最低': top_bottom_diff,
        '秩相关系数': avg_corr,
        '单调性得分': mono_score,
        '是否单调': mono_score > 0.6
    })

mono_df = pd.DataFrame(monotonicity_results)
print("\n分层收益与单调性:")
print("-"*90)
print(mono_df.round(6).to_string(index=False))

# ============================================================
# 7. 因子共线性分析
# ============================================================
print("\n" + "="*80)
print("因子共线性分析")
print("="*80)

# 使用最新日期截面数据
latest_date = df_processed['trade_date'].max()
latest_data = df_processed[df_processed['trade_date'] == latest_date][existing_factors].dropna()

corr_matrix = latest_data.corr()
print("\n因子相关性矩阵:")
print(corr_matrix.round(4))

# 找出高相关因子对
high_corr_pairs = []
for i in range(len(existing_factors)):
    for j in range(i+1, len(existing_factors)):
        corr = corr_matrix.iloc[i, j]
        if abs(corr) > 0.7:
            high_corr_pairs.append({
                '因子1': existing_factors[i],
                '因子2': existing_factors[j],
                '相关系数': corr
            })

if high_corr_pairs:
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values('相关系数', ascending=False)
    print(f"\n高相关因子对 (|corr| > 0.7):")
    print(high_corr_df.round(4).to_string(index=False))
else:
    print("\n无高相关因子对，共线性问题不严重")

# ============================================================
# 8. 因子换手率分析
# ============================================================
print("\n" + "="*80)
print("因子换手率分析")
print("="*80)

turnover_results = []
for factor in existing_factors:
    data = df_processed[['trade_date', 'ts_code', factor]].dropna()
    data = data.sort_values(['ts_code', 'trade_date'])
    
    # 计算每日分组
    data['group'] = data.groupby('trade_date')[factor].transform(
        lambda x: pd.qcut(x, q=5, labels=False, duplicates='drop') if len(x) >= 5 else np.nan
    )
    data = data.dropna(subset=['group'])
    
    turnovers = []
    for date in data['trade_date'].unique()[1:]:
        prev_date = data[data['trade_date'] < date]['trade_date'].max()
        if pd.isna(prev_date):
            continue
        
        current = data[data['trade_date'] == date][['ts_code', 'group']].set_index('ts_code')
        prev = data[data['trade_date'] == prev_date][['ts_code', 'group']].set_index('ts_code')
        merged = current.join(prev, how='inner', lsuffix='_cur', rsuffix='_prev')
        
        if len(merged) > 0:
            turnover = (merged['group_cur'] != merged['group_prev']).mean()
            turnovers.append(turnover)
    
    if turnovers:
        avg_turnover = np.mean(turnovers)
        turnover_results.append({
            '因子': factor,
            '平均换手率': avg_turnover,
            '换手率标准差': np.std(turnovers),
            '最大换手率': np.max(turnovers),
            '最小换手率': np.min(turnovers)
        })

turnover_df = pd.DataFrame(turnover_results).sort_values('平均换手率')
print("\n因子换手率统计:")
print("-"*90)
print(turnover_df.round(4).to_string(index=False))

# ============================================================
# 9. 因子综合评分
# ============================================================
print("\n" + "="*80)
print("因子综合评分")
print("="*80)

# 合并所有评价指标
if len(ic_df) > 0 and len(mono_df) > 0 and len(turnover_df) > 0:
    # 合并
    score_df = ic_df.merge(mono_df, on='因子', how='left')
    score_df = score_df.merge(turnover_df, on='因子', how='left')
    
    # 计算综合评分（归一化后加权）
    # IC_IR权重40%，单调性得分30%，换手率30%（换手率越低越好）
    score_df['IC_IR_norm'] = (score_df['IC_IR'] - score_df['IC_IR'].min()) / (score_df['IC_IR'].max() - score_df['IC_IR'].min() + 1e-10)
    score_df['单调性_norm'] = score_df['单调性得分']
    score_df['换手率_norm'] = 1 - (score_df['平均换手率'] - score_df['平均换手率'].min()) / (score_df['平均换手率'].max() - score_df['平均换手率'].min() + 1e-10)
    
    score_df['综合评分'] = (
        score_df['IC_IR_norm'] * 0.4 +
        score_df['单调性_norm'] * 0.3 +
        score_df['换手率_norm'] * 0.3
    )
    
    score_df = score_df.sort_values('综合评分', ascending=False)
    
    print("\n因子综合评分排名:")
    print("-"*90)
    display_cols = ['因子', 'IC均值', 'IC_IR', '单调性得分', '平均换手率', '综合评分']
    print(score_df[display_cols].round(4).to_string(index=False))
    
    # 保存
    score_df.to_csv('自建因子综合评分.csv', index=False, encoding='utf-8-sig')
    print(f"\n✅ 综合评分已保存: 自建因子综合评分.csv")

# ============================================================
# 10. 可视化
# ============================================================
print("\n" + "="*80)
print("生成可视化图表")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 10.1 IC均值排名
ax1 = axes[0, 0]
if len(ic_df) > 0:
    top_ic = ic_df.sort_values('IC均值', ascending=False)
    colors = ['green' if x > 0 else 'red' for x in top_ic['IC均值']]
    ax1.barh(top_ic['因子'], top_ic['IC均值'], color=colors, alpha=0.7)
    ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('IC Mean')
    ax1.set_title('Factor IC Mean Ranking')
    ax1.grid(True, alpha=0.3)

# 10.2 IC_IR分布
ax2 = axes[0, 1]
if len(ic_df) > 0:
    ax2.barh(ic_df.sort_values('IC_IR', ascending=False)['因子'], 
             ic_df.sort_values('IC_IR', ascending=False)['IC_IR'], 
             color='steelblue', alpha=0.7)
    ax2.axvline(x=0.3, color='red', linestyle='--', label='IC_IR=0.3')
    ax2.set_xlabel('IC_IR')
    ax2.set_title('Factor IC_IR Ranking')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

# 10.3 单调性得分
ax3 = axes[0, 2]
if len(mono_df) > 0:
    mono_sorted = mono_df.sort_values('单调性得分', ascending=False)
    colors = ['green' if x else 'red' for x in mono_sorted['是否单调']]
    ax3.barh(mono_sorted['因子'], mono_sorted['单调性得分'], color=colors, alpha=0.7)
    ax3.axvline(x=0.6, color='red', linestyle='--', label='Threshold 0.6')
    ax3.set_xlabel('Monotonic Score')
    ax3.set_title('Factor Monotonicity')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

# 10.4 换手率
ax4 = axes[1, 0]
if len(turnover_df) > 0:
    turnover_sorted = turnover_df.sort_values('平均换手率')
    ax4.barh(turnover_sorted['因子'], turnover_sorted['平均换手率'], 
             color='steelblue', alpha=0.7)
    ax4.set_xlabel('Average Turnover')
    ax4.set_title('Factor Turnover (Lower is Better)')
    ax4.grid(True, alpha=0.3)

# 10.5 综合评分
ax5 = axes[1, 1]
if 'score_df' in locals() and len(score_df) > 0:
    top_score = score_df.head(8)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_score)))
    ax5.barh(top_score['因子'], top_score['综合评分'], color=colors, alpha=0.8)
    ax5.set_xlabel('Composite Score')
    ax5.set_title('Top 8 Factors by Composite Score')
    ax5.grid(True, alpha=0.3)

# 10.6 分层收益示例（最佳因子）
ax6 = axes[1, 2]
if len(mono_df) > 0 and len(score_df) > 0:
    best_factor = score_df.iloc[0]['因子']
    factor_group_data = group_df[group_df['因子'] == best_factor]
    if len(factor_group_data) > 0:
        pivot = factor_group_data.pivot_table(index='日期', columns='分组', values='收益')
        mean_returns = pivot.mean()
        ax6.plot(range(len(mean_returns)), mean_returns, marker='o', 
                linewidth=2, markersize=8, color='steelblue')
        ax6.set_xlabel('Group (1=Low, 5=High)')
        ax6.set_ylabel('Average Return')
        ax6.set_title(f'Group Returns: {best_factor}')
        ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('自建因子评价汇总.png', dpi=150, bbox_inches='tight')
print(f"\n✅ 可视化已保存: 自建因子评价汇总.png")

# ============================================================
# 11. 总结报告
# ============================================================
print("\n" + "="*80)
print("自建技术因子检验报告 - 总结")
print("="*80)

print("\n【1. 因子计算情况】")
print(f"  目标因子数: 8个")
print(f"  成功计算: {len(existing_factors)}个")
print(f"  因子列表: {', '.join(existing_factors)}")

print("\n【2. IC分析结果】")
if len(ic_df) > 0:
    best_ic = ic_df.iloc[0]
    print(f"  最佳IC因子: {best_ic['因子']} (IC={best_ic['IC均值']:.4f}, IC_IR={best_ic['IC_IR']:.4f})")
    print(f"  IC为正的因子: {len(ic_df[ic_df['IC均值'] > 0])}个")
    print(f"  IC_IR>0.3的因子: {len(ic_df[ic_df['IC_IR'] > 0.3])}个")

print("\n【3. 单调性分析结果】")
if len(mono_df) > 0:
    print(f"  单调性良好的因子 (得分>0.6): {len(mono_df[mono_df['是否单调']])}个")
    if len(mono_df[mono_df['是否单调']]) > 0:
        print(f"  最佳单调性因子: {mono_df.iloc[mono_df['单调性得分'].argmax()]['因子']} (得分={mono_df['单调性得分'].max():.4f})")

print("\n【4. 换手率分析结果】")
if len(turnover_df) > 0:
    print(f"  平均换手率最低的因子: {turnover_df.iloc[0]['因子']} ({turnover_df.iloc[0]['平均换手率']:.4f})")
    print(f"  平均换手率最高的因子: {turnover_df.iloc[-1]['因子']} ({turnover_df.iloc[-1]['平均换手率']:.4f})")

print("\n【5. 综合评分Top 3】")
if 'score_df' in locals() and len(score_df) > 0:
    for i, row in score_df.head(3).iterrows():
        print(f"  {i+1}. {row['因子']}: 综合评分={row['综合评分']:.4f}, IC_IR={row['IC_IR']:.4f}, 单调性={row['单调性得分']:.4f}")

print("\n【6. 推荐使用的因子】")
if 'score_df' in locals() and len(score_df) > 0:
    recommended = score_df[score_df['综合评分'] > 0.5]['因子'].tolist()
    if recommended:
        print(f"  ✅ 推荐: {', '.join(recommended)}")
    else:
        print("  ⚠️ 无综合评分超过0.5的因子，建议优化因子构造")

print("\n" + "="*80)
print("报告生成完成！")
print("="*80)
print("\n输出文件清单:")
print("  1. 自建因子_预处理后.csv - 预处理后的完整数据")
print("  2. 自建因子综合评分.csv - 因子综合评分排名")
print("  3. 自建因子评价汇总.png - 可视化图表")