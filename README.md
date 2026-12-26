# 双足机器人强化学习

本仓库为《计算机科学与技术导论》课程展示代码。要求在 Gymnasium 的 BipedalWalker-v3 Hardcore 环境中，根据机器人姿态、腿部接地状态和激光测距等观测控制四个关节，并取得尽量高的分数。

## 运行评测

已在 Python 3.13 环境成功运行。

```bash
python -m pip install -r requirements.txt
python evaluate.py --no-render --seeds 1 3 5 7 9
```

## 实现与来源

本仓库使用 evaluation 对应的 v1.2.0 代码和权重。硬地形上的控制基于预训练的双 LSTM 策略，并加入动作校准。详见 [算法与改进说明](algorithm.md)。

- `train.py` 保留课程要求的 Agent 定义。
- `a2c.model` 是与该定义匹配的权重。
- `evaluate.py` 支持指定随机种子并输出逐局结果。

预训练策略来自 [LinHao-city/BipedalWalker-V3](https://github.com/LinHao-city/BipedalWalker-V3)。仓库保留[上游 MIT 许可](LICENSE-upstream)。

## 作者

| 姓名 | 学号 |
| --- | --- |
| HuYunjia | 2552189 |

