============================================================
【五分位收益方差分析（ANOVA）】
============================================================
选定因子：['return_5d', 'pct_from_ma_20', 'return_20d', 'volatility_20', 'ma_20']
分位数数量：5
✓ 创建目录：anova_quantile_test
============================================================
【加载数据】
============================================================
✓ 加载成功，共 468 行
  股票代码：['000065.SZ', '000066.SZ']
  ✓ 可用因子：['return_5d', 'pct_from_ma_20', 'return_20d', 'volatility_20', 'ma_20']


============================================================
【批量ANOVA分析】
============================================================

[1/5] 分析因子: return_5d

==================================================
ANOVA Analysis: return_5d
==================================================

Levene's Test (Homogeneity of Variance):
  Statistic: 22.7424
  p-value: 0.000000
  → 结论: 方差不齐 (p < 0.05)，使用 Welch ANOVA

使用 Kruskal-Wallis 非参数检验（方差不齐）:
  Kruskal-Wallis H-statistic: 67.6101
  p-value: 0.000000

结论: *** (p < 0.001)
  → 不同分位组之间的收益存在显著差异

Effect Size (Eta-squared): 0.1456
  → 大效应 (>= 0.14)

[2/5] 分析因子: pct_from_ma_20

==================================================
ANOVA Analysis: pct_from_ma_20
==================================================

Levene's Test (Homogeneity of Variance):
  Statistic: 17.7224
  p-value: 0.000000
  → 结论: 方差不齐 (p < 0.05)，使用 Welch ANOVA

使用 Kruskal-Wallis 非参数检验（方差不齐）:
  Kruskal-Wallis H-statistic: 60.0121
  p-value: 0.000000

结论: *** (p < 0.001)
  → 不同分位组之间的收益存在显著差异

Effect Size (Eta-squared): 0.1171
  → 中效应 (>= 0.06)

[3/5] 分析因子: return_20d

==================================================
ANOVA Analysis: return_20d
==================================================

Levene's Test (Homogeneity of Variance):
  Statistic: 18.1436
  p-value: 0.000000
  → 结论: 方差不齐 (p < 0.05)，使用 Welch ANOVA

使用 Kruskal-Wallis 非参数检验（方差不齐）:
  Kruskal-Wallis H-statistic: 26.4307
  p-value: 0.000026

结论: *** (p < 0.001)
  → 不同分位组之间的收益存在显著差异

Effect Size (Eta-squared): 0.0573
  → 小效应 (>= 0.01)

[4/5] 分析因子: volatility_20

==================================================
ANOVA Analysis: volatility_20
==================================================

Levene's Test (Homogeneity of Variance):
  Statistic: 19.7078
  p-value: 0.000000
  → 结论: 方差不齐 (p < 0.05)，使用 Welch ANOVA

使用 Kruskal-Wallis 非参数检验（方差不齐）:
  Kruskal-Wallis H-statistic: 7.3171
  p-value: 0.120048

结论: ns (p >= 0.05)
  → 不同分位组之间的收益无显著差异

Effect Size (Eta-squared): 0.0144
  → 小效应 (>= 0.01)

[5/5] 分析因子: ma_20

==================================================
ANOVA Analysis: ma_20
==================================================

Levene's Test (Homogeneity of Variance):
  Statistic: 3.9227
  p-value: 0.003830
  → 结论: 方差不齐 (p < 0.05)，使用 Welch ANOVA

使用 Kruskal-Wallis 非参数检验（方差不齐）:
  Kruskal-Wallis H-statistic: 4.3164
  p-value: 0.364873

结论: ns (p >= 0.05)
  → 不同分位组之间的收益无显著差异

Effect Size (Eta-squared): 0.0031
  → 微小效应 (< 0.01)

============================================================
【ANOVA汇总】
============================================================
        Factor      Test_Type  Statistic      P_Value  Significant     Levene_P  Eta_Squared
     return_5d Kruskal-Wallis  67.610107 7.249268e-14         True 3.599498e-17     0.145555
pct_from_ma_20 Kruskal-Wallis  60.012128 2.883889e-12         True 1.508485e-13     0.117130
    return_20d Kruskal-Wallis  26.430731 2.590584e-05         True 7.419223e-14     0.057297
 volatility_20 Kruskal-Wallis   7.317148 1.200479e-01        False 5.402089e-15     0.014373
         ma_20 Kruskal-Wallis   4.316422 3.648732e-01        False 3.829703e-03     0.003082


============================================================
【ANOVA分析完成】
============================================================
显著因子数 (p < 0.05): 3/5

显著因子列表：
  return_5d: p=0.000000 ***, Eta²=0.1456
  pct_from_ma_20: p=0.000000 ***, Eta²=0.1171
  return_20d: p=0.000026 ***, Eta²=0.0573

============================================================
✓ ANOVA分析完成！
============================================================