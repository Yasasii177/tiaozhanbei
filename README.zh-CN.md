# shuqiyuan：多路线数学推理智能体

**中文** | [English](README.md)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)

面向竞赛风格数学题的**模型无关编排层**。它并行运行独立推理路线，执行答案契约校验，对候选进行投票，遇分歧时交给独立裁决者复算，并可用受限 Python 沙箱验证有限计算。

> **定位。** 这是团队竞赛实现，不是训练好的模型，也不是榜单成绩。仓库不包含评测数据集、模型权重或准确率声明。Python 沙箱只是防护栏，不是安全边界。

## 工作流程

```text
题目 + 元数据
      │
      ├─ 任务画像
      ├─ 构建型路线 ─┐
      └─ 质疑型路线 ─┴─ 答案抽取 + [ANS] 槽位校验
                              │
                        共识投票（至少 2 个一致）
                              │
             ┌────────────────┴────────────────┐
        有限 / 可计算                        其他情况
        受限 Python 执行                  结构型路线
             └────────────────┬────────────────┘
                        冲突检测
                              │
                    裁决 / 恢复
                              │
                最终回答 + 结构化 trace
```

智能体本身**不调用**模型。你传入一个小型 client 对象，因此可以接入任意 OpenAI 兼容 API、本地模型或测试替身。

## 模块划分

| 模块 | 职责 |
|---|---|
| [`user_agent.py`](user_agent.py) | 流程编排、调用预算、trace 收集、结果组装与 `ReasoningAgent.solve()`。 |
| [`reasoning_harness.py`](reasoning_harness.py) | 任务画像、提示词、答案抽取与归一化、投票、兜底、最终格式化。 |
| [`sandbox_tool.py`](sandbox_tool.py) | Python 代码块抽取、AST 校验、受限子进程执行，以及 Z3 整数线性辅助函数。 |
| [`tool_harness.py`](tool_harness.py) | 基于 SymPy 的确定性检查：相等、代入、共线、垂直、距离比。 |
| [`adaptive_harness.py`](adaptive_harness.py) | 旧版 boxed 答案解析；主流程仅复用 `extract_answer`。 |

## 环境要求

- Python 3.10+
- `pip install -r requirements.txt`

`sympy` 用于确定性检查；仅当生成的代码调用 `solve_integer_linear` 时才需要 `z3-solver`。

## 使用方法

实现 client 契约：

```python
class MyClient:
    # 可选：存在该属性时，智能体可能传入 thinking_override。
    thinking_mode = False
    # 可选：若 API 返回被截断，设为 True。
    last_response_truncated = False

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        thinking_override: bool | None = None,
    ) -> str:
        # 在这里调用你的模型，返回纯文本。
        ...
```

然后运行：

```python
from user_agent import ReasoningAgent

agent = ReasoningAgent(
    MyClient(),
    max_model_calls=4,
    solve_max_tokens=131072,
    review_max_tokens=16384,
    slow_route_ms=180_000,
)

result = agent.solve(
    problem="求所有正整数 n，使 n^2 + 1 为完全平方数。",
    metadata={"idx": 1, "subject": "number theory", "answer_type": ["INT"]},
)

print(result["final_response"])
print(result["validation_status"], result["model_calls"])
```

返回字典包含：

| 字段 | 含义 |
|---|---|
| `final_response` | 以 `FINAL_ANSWER: \boxed{...}` 结尾的文本。 |
| `trace` | 分阶段结构化事件。 |
| `route` | 识别出的题型。 |
| `domain` | 识别出的领域。 |
| `model_calls` | 实际消耗的模型调用数。 |
| `validation_status` | `consensus`、`adjudicated`、`verified` 或 `unverified`。 |

默认调用预算为 **4 次**（`max_model_calls`，范围 1–4）。

## 项目结构

```text
shuqiyuan/
├── .gitignore
├── requirements.txt
├── user_agent.py
├── reasoning_harness.py
├── sandbox_tool.py
├── tool_harness.py
├── adaptive_harness.py
└── 技术报告.md
```

## 已知限制

- **沙箱不是安全边界。** AST 检查能拦截常见危险导入与调用，但无法防御所有动态逃逸（`getattr`、`__builtins__` 等）。不要用它执行不可信代码。
- **平台差异。** POSIX 资源限制仅在 POSIX 系统生效；Windows 下依赖子进程超时。
- **不判断数学等价。** 归一化只处理常见 LaTeX 差异，不能证明 `1/2 == 0.5 == \frac{1}{2}`。
- **无 API 重试与全局时限。** client 异常会写入 trace，但没有重试策略或端到端时间预算。
- **trace 未脱敏。** 错误与工具摘要可能包含异常文本或 stderr。
- **遗留 / 实验路径。** `adaptive_harness.py` 大部分为遗留代码；`tool_harness.py` 中的 `CHECKS_JSON` 未被主流程提示。
- **输出边界情况。** 当推理文本为空时，`format_final_response` 可能只返回 `\boxed{...}` 而缺少 `FINAL_ANSWER:` 前缀。

## 文档

- [`技术报告.md`](技术报告.md) — 完整说明全流程、边界情况与已知问题的中文技术报告。

## 致谢

使用 [SymPy](https://www.sympy.org/) 与 [Z3](https://github.com/Z3Prover/z3) 构建。项目仅使用公开库，未内嵌第三方源码。

## 许可

未授予任何许可证。本项目为团队竞赛作品，仅私下共享评审，请勿再分发。
