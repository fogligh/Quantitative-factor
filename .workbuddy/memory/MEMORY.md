# 项目长期记忆

## 项目信息
- 项目路径：`d:\a111111\因子挖掘\因子挖掘模拟\`
- 虚拟环境：`yinzi\`（Python 3.12.7，Anaconda 基座）
- 激活方式：`& "d:\a111111\因子挖掘\因子挖掘模拟\yinzi\Scripts\python.exe"`

## 关键文件
| 文件 | 用途 |
|------|------|
| `datap.py` | 同花顺数据爬虫（Selenium + undetected-chromedriver） |
| `factor_mining_system.py` | 因子挖掘系统主程序 |
| `visualization.py` | 可视化模块 |
| `web_interface.py` | Web 界面 |

## 环境注意事项
- Python 3.12 已移除 `distutils`，需要 `setuptools` 作为替代，已安装
- undetected-chromedriver 3.5.5 在 Python 3.12 下需要 setuptools

## 爬虫模块（datap.py）
- 主类：`THSCrawler(headless=False)`，支持 with 语句
- 数据输出目录：`data_output/`（自动创建）
- 快捷函数：`fetch_stock_quote`, `fetch_limit_up`, `fetch_limit_down`, `fetch_rank`, `fetch_sectors`, `fetch_north_fund`, `fetch_financial`
