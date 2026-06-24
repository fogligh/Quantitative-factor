  ✓ 保存市场效率图：market_efficiency_combined.png
  ✓ 保存市场效率图：market_efficiency_000065.SZ.png
  ✓ 保存市场效率图：market_efficiency_000066.SZ.png

============================================================
【因子有效性验证（结合市场效率）】
============================================================

因子有效性验证结果：
        Factor        IC   Rank_IC  Long_Short               Effectiveness    Score
     return_5d  0.460249  0.384705    0.037412   Strong (Efficient Market) 4.661661
pct_from_ma_20  0.419239  0.363863    0.031366   Strong (Efficient Market) 3.975056
  volume_ratio  0.378251  0.274352    0.021966   Strong (Efficient Market) 2.953116
    return_20d  0.249509  0.239673    0.023003   Strong (Efficient Market) 2.799352
pct_from_ma_60  0.246289  0.180126    0.018019   Strong (Efficient Market) 2.294507
     amplitude  0.282607  0.137221    0.013005   Strong (Efficient Market) 1.865680
         ma_60 -0.137360 -0.132320   -0.014672   Strong (Efficient Market) 1.741872
    return_60d  0.093883  0.088491    0.011373   Strong (Efficient Market) 1.325050
 volatility_10  0.106488  0.089014    0.009516   Strong (Efficient Market) 1.164535
 volatility_20  0.116145  0.097937    0.009229   Strong (Efficient Market) 1.155229
         close  0.100249  0.077374    0.009209   Strong (Efficient Market) 1.121387
         ma_20 -0.086828 -0.089918   -0.007400   Strong (Efficient Market) 0.913676
          high  0.045708  0.016282    0.005652   Strong (Efficient Market) 0.656603
         ma_10 -0.059379 -0.067080   -0.004153   Strong (Efficient Market) 0.534109
        atr_14  0.027863  0.049097    0.004093   Strong (Efficient Market) 0.465069
          open -0.021443 -0.060038   -0.001899   Strong (Efficient Market) 0.232782
          ma_5 -0.035752 -0.052682   -0.001481   Strong (Efficient Market) 0.219577
           low  0.017248 -0.004126    0.003061 Moderate (Efficient Market) 0.170298
 volatility_60  0.005574  0.015898    0.002949     Weak (Efficient Market) 0.002787

绘制因子验证图...
  ✓ 保存因子验证图：factor_validation.png

============================================================
【保存结果】
============================================================
✓ 市场效率结果已保存
✓ 正态性检验结果已保存
✓ 自相关检验结果已保存
✓ 因子验证结果已保存

============================================================
【检验完成】
============================================================

市场效率结论:
  ADF检验: 平稳
  KPSS检验: 平稳
  综合结论: 平稳（非随机游走）

收益率分布正态性:
  偏度: 0.2296
  峰度: 1.3857
  综合结论: 不符合正态分布

因子有效性验证:
  验证因子数: 19
  强有效因子: 17个
    ['return_5d', 'pct_from_ma_20', 'volume_ratio', 'return_20d', 'pct_from_ma_60', 'amplitude', 'ma_60', 'return_60d', 'volatility_10', 'volatility_20', 'close', 'ma_20', 'high', 'ma_10', 'atr_14', 'open', 'ma_5']
  中等有效因子: 1个
    ['low']

============================================================
✓ 市场效率检验与因子有效性验证完成！
============================================================
