# 面向长短请求混跑的单卡 LLM 推理优化（基于 nano-vLLM）

短请求 A 刚生成第一个 token，这时来了一个输入长度为 2,048 的长请求 B。每轮最多处理 512 个 token。**A 什么时候能拿到第二个 token？**

在 [原版 nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 上，A 连续等了 4 轮。虽然 B 的输入已经分块，调度器每轮仍然优先处理 Prefill，直到第 5 轮才轮到 A 继续生成。

| B 到达后的调度轮次 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---|---|---|---|---|
| 原版实测 | B × 512 | B × 512 | B × 512 | B × 512 | A × 1 |
| 混合调度目标 | **A × 1** + B × 511 | B × 512 | B × 512 | B × 512 | B × 1 |

假设 A 只需再生成 1 个 token。按第二行的方案，A 会提前 4 轮完成，B 的首个 token 则要晚一轮生成。**这个项目研究如何在单张 GPU 上分配计算预算和 KV Cache，兼顾短请求的生成间隔、长请求的首 token 延迟和整体吞吐量。**

[复现双请求实验](docs/experiments.md#replay) · [查看分块采样对照](docs/experiments.md#sampling) · [回放在线负载](docs/experiments.md#online)

## 当前进展

[调度器](nanovllm/engine/scheduler.py) 用 `StepPlan` 记录每条请求的起始位置、计算长度、执行阶段和采样条件。[纯 Decode 批次](tests/test_decode_budget.py) 同时受 token 预算和最大并发数限制。当前执行器仍分开运行 Prefill 和 Decode。[在线回放脚本](bench_online.py) 分别记录每轮 Prefill 和 Decode 的 token 数，以及每条请求的输出时间戳。

### 跳过中间分块的词表投影和采样

在 RTX 5070 Ti 上用 Qwen3-0.6B 做单请求对照，输入 2,048 个 token，每轮预算 512，贪心生成 1 个 token。

| 每个请求的统计 | [优化前 `a665110`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/a665110c1b9e23890d2d68646aecb8ea8717c5dc) | [优化后 `593501a`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/593501ada60eb72e59fc3b1d7d0596a4e39059d5) |
|---|---:|---:|
| Transformer 前向次数 | 4 | 4 |
| LM Head 调用次数 | 4 | 1 |
| 采样器调用次数 | 4 | 1 |
| 输出 token ID | 291 | 291 |

前三轮要预测的 token 都已经包含在输入中。[ModelRunner](nanovllm/engine/model_runner.py) 仍计算并写入 KV，只有整批请求都还没读完输入时，才跳过词表投影和采样。5 组输入长度的输出 ID 均与优化前一致。

这次改动减少了中间分块的计算。双请求复测中，A 仍要等 4 轮。要缩短这段等待，还需要改变调度顺序。

## 快速复现

以下命令适用于配有 NVIDIA GPU 的 Linux 或 WSL2 环境。使用 Python 3.10–3.12，先安装与 CUDA 匹配的 PyTorch 和 FlashAttention 2。具体版本见[实验环境](docs/experiments.md)。

```bash
git clone https://github.com/jfffyy/nano-vllm-mixed-workloads.git
cd nano-vllm-mixed-workloads
python -m pip install -e .
export MODEL="$HOME/models/Qwen3-0.6B"
hf download Qwen/Qwen3-0.6B --local-dir "$MODEL"
python bench_online.py --output run.json
python tests/test_chunked_prefill.py
```

已有模型时，将 `MODEL` 指向本地模型目录并跳过下载。

- `bench_online.py` 按 0、10、20 ms 回放短、长、短三条请求，预期共生成 144 个 token，记录 141 个相邻生成间隔。它与页首按调度轮次注入 B 的双请求实验分开计量。
- `test_chunked_prefill.py` 中，查看 `prompt=2048` 对应的 4 行。前三行应为 `logits=[] calls=0`，最后一行应为 `calls=1 sampled=1 appended=1`。

## 后续优化与验证计划

| 方向 | 要验证的问题 | 对照指标 |
|---|---|---|
| Prefill / Decode 混合调度 | 先分配 Decode 预算，再用剩余位置处理长输入，短请求能少等多久？ | 分长短请求统计首 token 延迟（TTFT）、生成间隔（ITL）和输出吞吐量 |
| KV Cache 管理 | 为即将跨块的 Decode 预留空间、复用同批公共前缀，能避免多少抢占和重算？ | 抢占次数、实际计算的输入 token 数、新请求等待时间 |
| Triton 算子融合 | 把残差加法和 RMSNorm 合并后，相比已有编译版能节省多少时间？ | 数值误差、算子耗时、端到端吞吐量 |
| INT8 KV Cache 原型 | 计入量化参数和反量化开销后，固定显存能多容纳多少请求？ | 实际显存、注意力误差、并发容量和 ITL |
| 异步流式服务 | 客户端取消长请求后，能否回收 KV 块并继续服务其他请求？ | 首次返回有效文本的时间、取消后剩余活跃块数 |

## 代码来源

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 开发，保留 [MIT 许可](LICENSE)。原版基线固定为 `bb823b3`，已有分块 Prefill、前缀缓存和 CUDA Graph。分块采样对照使用本仓库的两个开发版本。当前公开的实验结果限于 Qwen3-0.6B 单卡。

更多入口见 [生成示例](example.py)、[与 Hugging Face 的数值对照](tests/test_accuracy.py) 和 [Prefill / Decode 性能分析](tests/profile_step.py)。
