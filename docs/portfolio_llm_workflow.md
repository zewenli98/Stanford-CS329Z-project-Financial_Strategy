# 组合模型从哪里进入每日流程

`scripts/run_llm_portfolio_days.py` 是兼容入口，调用与 `scripts/run_llm_portfolio_rebalance.py` 相同的主程序。盘前读取用户账户，A 根据历史行情调仓，B 额外参考共享的振幅预测和排名。收盘后分别给两组评分并结转。

- [从用户出发的流程图与运行命令](../README.md)
- [每日调仓、成交规则与配对评分](portfolio_rebalance_workflow.md)
- [研究子代理、证据与逐股解释](adaptive-range-v1.md)
