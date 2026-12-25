# 双足机器人强化学习

《计算机科学与技术导论》课程展示。在 Gymnasium 的 BipedalWalker-v3 Hardcore 环境中，策略根据机器人姿态、腿部接地状态和激光测距等观测控制四个关节。

## 运行评测

已在 Python 3.13 环境运行。安装 Box2D 时如需从源码构建，请先准备 SWIG 和 C++ 编译工具。

```bash
python -m pip install -r requirements.txt
python evaluate.py --no-render --seeds 1 3 5 7 9
```

需要窗口预览时，安装 `matplotlib` 并去掉 `--no-render`。请只用评测脚本加载可信来源的 PyTorch 权重。

## 实现与来源

本仓库使用 evaluation 对应的 v1.2.0 代码和权重。硬地形上的控制基于预训练的双 LSTM 策略，并加入动作校准。详见 [算法与改进说明](algorithm.md)。

- `train.py` 保留课程要求的 Agent 定义。
- `a2c.model` 是与该定义匹配的权重。
- `evaluate.py` 支持指定随机种子并输出逐局结果。

在原项目 Python 环境中，种子 1 的无界面运行累计奖励约为 314.21，未摔倒。这是一局启动验证。

预训练策略来自 [LinHao-city/BipedalWalker-V3](https://github.com/LinHao-city/BipedalWalker-V3)。仓库保留[上游 MIT 许可](LICENSE-upstream)。

