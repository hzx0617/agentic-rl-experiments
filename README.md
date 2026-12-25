# Agentic RL experiments

Qwen3-8B 的多轮训练、环境状态信用分配、动作记忆与逐题对照。私有实验交接，单种子 43。

[实验分析与后续计划](RESULTS.md) · [早期四基线和 ToolPrism](early25.md) · [68 个正式评测点](live25_summary.csv) · [完整源码 ZIP](agentic-rl-experiments-source.zip) · [Git 历史包](agentic-rl-experiments.bundle)

## 如何开始

下载源码 ZIP 后解压，或在本仓库执行下列命令，从 Git bundle 还原完整的 658 个跟踪文件和提交历史。根目录中的 Python 文件方便在线阅读，训练和完整测试请在还原后的目录运行。

~~~bash
shasum -a 256 -c SHA256SUMS
git clone -b main ./agentic-rl-experiments.bundle experiments
cd experiments
python3 -B handoff/check_results.py
python3 -B handoff/check_local.py
python3 -B explore25/verify.py
bash explore25/run512.sh
~~~

最后一条仅预演。实际训练需要 GPU、基座和对应的环境依赖。阅读完整源码中的 README.md 和 explore25/SCALE.md。当前仓库不含权重、访问密钥或原始训练日志。

## 核心结论

- WebShop 第 80 步和 ALFWorld 第 40 步，V1 成功率分别为 20.40% 和 9.70%，低于同预算 GRPO 与 GiGPO。
- Sokoban 第 30 步 V1 领先，到第 50 步仅比 GiGPO 多解 2 题，尚无稳定终点优势。
- 全新 64 题冻结策略头实验中，加入局内动作记忆后 GRPO 式策略头从 18 题升到 29 题，V1 从 19 题升到 29 题。建议在 512 道独立题上比较动作记忆与仅过滤已知无效动作。

## 在线阅读

[原始信用分配](state_credit.py) · [训练变体](credit25.py) · [局内动作记忆](memory.py) · [快速训练](pilot.py) · [扩量复验](expand_heads.py) · [正式启动器](scale.py) · [正式配对比较](compare.py)

快照时间 2026-12-25 13:02 北京时间。后续结果以新测量为准。
