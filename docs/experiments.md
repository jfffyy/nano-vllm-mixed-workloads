# 单卡长短请求实验

[返回首页](../README.md) · [双请求回放](#replay) · [采样对照](#sampling) · [在线负载](#online) · [配对复测](#paired) · [KV 预留](#reservation) · [同批前缀共享](#prefix-sharing)

在仓库根目录执行命令，先按 [README](../README.md) 准备环境并将 `MODEL` 设置为 Qwen3-0.6B 的绝对路径。对照命令通过 `git archive` 在临时目录展开固定提交，保留当前工作区。需要完整的 Git 历史。

| 条件 | 本次复现环境 |
|---|---|
| 硬件与系统 | 单张 RTX 5070 Ti，WSL2 |
| 软件 | Python 3.12.3，PyTorch 2.8.0+cu128，Triton 3.4.0，FlashAttention 2.8.3，Transformers 4.57.6 |
| 模型执行 | Qwen3-0.6B，单卡。前两节关闭 CUDA Graph，其余按组设置 |
| 调度配置 | 前五节每轮最多 512 个 token，第六节为 16,384。每轮最多 8 条请求，最大序列长度 4,096，显存利用率参数 0.5 |

<a id="replay"></a>
## 1. 为什么分块之后还会停顿

A 输入 64 个 token，要求输出 2 个。A 生成第一个 token 后，再插入输入长度为 2,048、只需输出 1 个 token 的 B。输入直接使用两段不同的整数 ID，避免共享前缀。两条请求均设置 `temperature=0.6` 并忽略 EOS，以固定输出长度。

```bash
(
  set -e
  work=$(mktemp -d)
  git archive bb823b3 | tar -x -C "$work"
  cd "$work"
  python - <<'PY'
import os
from nanovllm import LLM, SamplingParams

llm = LLM(os.environ["MODEL"], enforce_eager=True, max_model_len=4096,
          max_num_batched_tokens=512, max_num_seqs=8, gpu_memory_utilization=0.5)
llm.add_request(list(range(64)), SamplingParams(temperature=0.6, max_tokens=2, ignore_eos=True))
a = llm.scheduler.waiting[0]
llm.step()
print(0, a.num_completion_tokens, "-")
llm.add_request(list(range(2048, 4096)), SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True))
b = llm.scheduler.waiting[0]
for step in range(1, 7):
    if llm.is_finished():
        break
    llm.step()
    print(step, a.num_completion_tokens, b.num_completion_tokens)
assert llm.is_finished()
PY
)
```

三列依次是调度轮次、A 累计输出数、B 累计输出数。`-` 表示 B 尚未到达。把命令中的 `bb823b3` 换成 `593501a` 可复测跳过采样后的版本。两个提交上观察到的序列相同。

```text
0 1 -
1 1 0
2 1 0
3 1 0
4 1 1
5 2 1
```

第 1～4 轮，A 的累计输出一直为 1。原版 [Scheduler.schedule](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) 选到 Prefill 请求后就返回，Decode 队列只能等待。

要复现首页的混合调度行，在当前仓库根目录直接运行上面从 `python - <<'PY'` 到 `PY` 的部分，构造 `LLM` 时加上 `decode_first=True`。本机实测 A 在 B 到达后第 1 轮完成，B 的 5 轮输入量依次为 511、512、512、512、1。每轮耗时随批次构成变化，轮次差不能直接换算成毫秒。

<a id="sampling"></a>
## 2. 哪些预测会被丢弃

单请求实验用贪心采样，每次只生成 1 个 token。优化前的开发提交 `a665110` 已支持贪心采样。两个版本使用同一份 [测试脚本](https://github.com/jfffyy/nano-vllm-mixed-workloads/blob/593501ada60eb72e59fc3b1d7d0596a4e39059d5/tests/test_chunked_prefill.py)，在预热后注册 hook。

```bash
(
  set -e
  work=$(mktemp -d)
  for rev in a665110 593501a; do
    git archive --prefix="$rev/" "$rev" | tar -x -C "$work"
    git show 593501a:tests/test_chunked_prefill.py > "$work/$rev/tests/test_chunked_prefill.py"
    echo "$rev"
    python "$work/$rev/tests/test_chunked_prefill.py"
  done
)
```

按 `prompt` 分组，统计 `hidden` 非空的行数作为 Transformer 前向次数，统计 `logits` 非空的行数作为 LM Head 次数，对 `calls` 求和得到采样次数。每组 `appended` 的和应为 1。

| 输入 token | 前向次数（前后相同） | LM Head 次数（前 → 后） | 采样次数（前 → 后） | 输出 ID（前后相同） |
|---:|---:|---:|---:|---:|
| 511 | 1 | 1 → 1 | 1 → 1 | 198 |
| 512 | 1 | 1 → 1 | 1 → 1 | 198 |
| 513 | 2 | 2 → 1 | 2 → 1 | 198 |
| 1,025 | 3 | 3 → 1 | 3 → 1 | 198 |
| 2,048 | 4 | 4 → 1 | 4 → 1 | 291 |

以 513 个输入 token 为例，第一轮读完 512 个位置，第 513 个已经由用户提供。引擎可以跳过预测，但必须写入前 512 个位置的 KV，下一轮才能正确计算注意力。对于不超过预算的 511 和 512，两版都只调用一次采样器。这里统计的是调用次数，未测量端到端加速比。

<a id="online"></a>
## 3. 在同一张卡上回放长短请求

[`1a9444b`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/1a9444bb22dddcb6ff8641f903f57118a7d1e2a4) 引入了逐请求的执行计划和回放脚本。下图展示一轮执行中如何决定采样。

```mermaid
flowchart LR
    A[请求入队] --> B[调度器生成 StepPlan]
    B --> C[模型前向并写入 KV]
    C --> D{本轮有请求需要采样吗}
    D -->|有| E[仅投影需要采样的行并按请求位置回填]
    D -->|无| F[更新 KV 进度]
    E --> F
    F --> G[返回已完成请求和本轮统计]
```

```bash
python -m unittest discover -s tests
python bench_online.py --output .cache/eager.json
python bench_online.py --decode-first --output .cache/eager-mixed.json
python bench_online.py --cuda-graph --output .cache/default.json
python bench_online.py --cuda-graph --decode-first --output .cache/mixed.json
```

脚本先预热，再按计划到达时间回放。A、B、C 输入分别为 64、2,048、64 个 token，输出长度固定为 64、16、64。默认依次在 0、10、20 ms 到达，加上 `--simultaneous` 可让三条请求同时到达。

- `requests` 保存每条请求的计划到达时间、实际入队时间和每个输出 token 的时间戳。首个时间戳减去计划到达时间得到 TTFT，相邻时间戳之差得到 ITL。
- `steps` 保存每轮 Prefill 和 Decode 的 token 数、空闲块数与抢占记录，可以用来定位生成停顿。
- `summary` 汇总 3 条请求的 144 个输出 token 和 141 个 ITL 样本。输出吞吐量用总输出数除以从首次计划到达到最后完成的秒数。

时间戳取自本地引擎的每轮返回时刻，不含 HTTP 传输或客户端渲染。脚本默认使用 Eager 和 Prefill 优先调度。`--decode-first` 开启混合调度，`--cuda-graph` 允许纯 Decode 批次回放计算图。两个开关可以独立使用。

### 四组对照

四组均使用当前开发版，按上述顺序在独立进程中运行。每组预热后测 5 次，每次都用新调度器避免命中前缀缓存。命令行每次生成一份报告。下表取每组各项指标的中位数，时间单位为 ms。

| 调度 | 纯 Decode | A 最长间隔 | B 的 TTFT | 平均 TPOT | ITL P99 | 输出 token/s |
|---|---|---:|---:|---:|---:|---:|
| 默认 | Eager | 86.86 | 71.68 | 17.64 | 43.83 | 118.93 |
| 混合 | Eager | 51.02 | 100.28 | 23.47 | 49.90 | 85.65 |
| 默认 | CUDA Graph | 89.91 | 77.93 | 4.12 | 11.26 | 484.52 |
| 混合 | CUDA Graph | 49.96 | 171.56 | 4.84 | 36.37 | 338.55 |

A 最长间隔取首个短请求的 63 次 ITL 中的最大值。每次先对三个请求的 TPOT 取平均，再对全部 141 个间隔计算 ITL P99。只有一次特别长的停顿时，P99 可能看不出它对 A 的影响。

<a id="paired"></a>
## 4. 在同一进程中配对复测

为减少启动和测试顺序的影响，复用同一份权重和计算图，每对交替先后顺序。下面的脚本读取第 3 节的 `.cache/default.json`，保留相同输入与计划到达时间。先预热两对，再测十对。

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import median

import torch
from bench_online import run_requests
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler

source = json.loads(Path(".cache/default.json").read_text(encoding="utf-8"))
assert not source["config"]["enforce_eager"]
llm = LLM(source["model"], **source["config"])
requests = source["requests"]
prompts = [r["prompt_ids"] for r in requests]
arrivals = [r["arrival_ms"] for r in requests]
params = [SamplingParams(temperature=0, max_tokens=r["max_tokens"], ignore_eos=True) for r in requests]
stats = {False: [], True: []}
for i in range(12):
    for mixed in ((False, True) if i % 2 == 0 else (True, False)):
        assert llm.is_finished()
        llm.decode_first = mixed
        llm.scheduler = Scheduler(llm.model_runner.config)
        torch.cuda.synchronize()
        report = run_requests(llm, prompts, params, arrivals)
        rows = report["requests"]
        assert [r["token_ids"] for r in rows] == [r["token_ids"] for r in requests]
        assert sum(s["prefill_tokens"] for s in report["steps"]) == 2176
        if i >= 2:
            stats[mixed].append((max(rows[0]["itl"]), rows[1]["ttft"], report["summary"]["throughput_tok_s"]))

for mixed, samples in stats.items():
    print("decode_first", mixed, "A 最大 ITL、B TTFT、输出吞吐量", *map(median, zip(*samples)))
PY
```

| 调度 | A 最长间隔中位数 | B 首 token 延迟中位数 | 输出吞吐量中位数 |
|---|---:|---:|---:|
| 默认 | 75.91 ms | 63.02 ms | 463.70 token/s |
| 混合 | 30.24 ms | 109.46 ms | 432.09 token/s |

这 10 对中，A 的最长停顿全部缩短，B 的首 token 延迟有 9 对增加，吞吐量有 7 对下降。两种策略都执行了 63 步纯 Decode。单独记录图回放时，两组均命中 63 次。

差异集中在第 2～6 步。默认调度用 4 步处理 B，再用 1 步处理 C。混合调度前 4 步各为 A 留出 1 个位置，第 6 步处理 A 的 Decode、B 剩余的 4 个输入和 C 的 64 个输入。这 5 步的累计耗时中位数从 71.85 ms 增至 95.25 ms。仅凭步骤耗时还无法把增量归因于某个算子。这组结果只覆盖上述三请求负载。

整理代码后用上方脚本再次回放 10 对。A 的最长间隔中位数从 109.31 ms 降至 35.98 ms，B 的首 token 延迟中位数从 97.10 ms 增至 120.33 ms，输出吞吐量中位数从 402.72 增至 411.04 token/s。两轮的吞吐量变化方向不同，因此暂不据此判断吞吐量是否改善。

<a id="reservation"></a>
## 5. 为下一步 Decode 预留一块，B 要多等多久？

设置 `decode_first=True`，比较 `enable_kv_reservation` 关闭和开启。每块容纳 256 个 token。A 输入 255 个 token，输出首个 token 后加入输入长度为 257 的 B。两条请求各贪心生成 3 个 token，忽略 EOS。GPU 上分配了 198 个块，实验将调度器可用的块限制为 3 个。

| 调度步 | 关闭预留 | 动态预留 |
|---|---|---|
| 1 | A 读入 255 个 token | 相同 |
| 2 | A 填满第一块，B 读入 257 个 token | A 填满第一块，为下一步留一块，B 等待 |
| 3 | 抢占 B，A 跨块并完成 | A 跨块并完成，B 等待 A 释放块 |
| 4 | B 复用前 256 个位置，计算余下 2 个位置 | B 读入 257 个 token |
| 5 | B 完成 | B 解码 |
| 6 | 已结束 | B 完成 |

关闭预留时，第 4 步处理的两个位置分别是最后一个输入和第一个输出。只有最后一个输入已经计算过，所以抢占带来 1 个位置的重算。把 B 的输入改为 511 个 token，前缀仍命中 256 个位置，重算量就变成了 255。

| 纯 Decode | 预留 | B 的 TTFT (ms) | 两请求平均 TPOT (ms) | 输出 token/s |
|---|---|---:|---:|---:|
| CUDA Graph | 关闭 | 17.30 | 11.36 | 95.36 |
| CUDA Graph | 动态 | 21.73 | 3.10 | 120.50 |
| Eager | 关闭 | 16.31 | 21.97 | 62.91 |
| Eager | 动态 | 54.68 | 21.40 | 47.31 |

上表使用 B 输入 257 的负载。每个模式预热 2 轮，再测 12 轮，表中取中位数。每轮复用模型并重建调度器。另设固定留一块的对照，三种策略的六种顺序各出现两次。测试进程将 PyTorch 重编译上限设为 32。B 的 TTFT 从它到达时算起，吞吐量按 6 个输出除以整批耗时计算。

动态预留将纯 Decode 从 2 步增加到 4 步。开启 CUDA Graph 时有 10 对吞吐量上升，Eager 下有 3 对上升。把池扩大到 4、8 或 16 块，两种策略都无抢占且调度轨迹相同。此处的吞吐量差异只代表这组双请求实验。

用固定输出复查块分配、抢占和短请求借块的边界，无需加载模型权重。

```bash
python tests/test_prefill_priority.py KVReservationTest -v
```

<a id="prefix-sharing"></a>
## 6. 同一批请求能否只计算一次公共前缀？

8 条请求 A 至 H 同时到达，每条输入 2,048 个 token。前 1,792 个相同，后 256 个各不相同。每块存 256 个 token，因此可以共享 7 个完整块。每条请求贪心生成 8 个 token，忽略 EOS。

| `prefix_sharing` | 每次 Prefill 的输入 token 数 | 请求如何复用公共块 |
|---|---:|---|
| `off` | 16,384 | 只查历史缓存。冷启动时 8 条请求各算 2,048 个 |
| `defer`（默认） | 2,048 + 1,792 | 先算完 A，下一轮 B 至 H 各算 256 个 |
| `in_batch` | 3,840 | 同一轮算 A 的 2,048 个和 B 至 H 的 7 × 256 个 |

同批共享时，A 的块表可以是 `[0, 1, 2, 3, 4, 5, 6, 7]`，B 的是 `[0, 1, 2, 3, 4, 5, 6, 8]`。在每一层，Attention 先在同一条 CUDA 流上写入本轮所有新 KV，再通过块表读取。B 只写块 8，计算注意力时仍能读到前面 7 块。8 条请求在 Prefill 时共用 7 + 8 = 15 个物理块。

调度器只在本轮临时登记已选请求能写满的块，读取方要保留最后一个输入块用于采样。模型执行成功后才把新块加入全局缓存。若前向抛出异常，调度器释放本轮请求的块引用并重新排队，调用方会收到原异常。

在仓库根目录运行。脚本复用同一份模型权重，每次回放重建调度器，从空缓存开始。无共享时需要至少 72 个块以容纳输入和后续生成，本次可用 182 个块。每种策略预热 2 轮，正式测量 12 轮，六种执行顺序各出现两次。纯 Decode 开启 CUDA Graph。

```bash
python bench_prefix.py --model-path "$MODEL"
python bench_prefix.py --model-path "$MODEL" --decode-first
python bench_prefix.py --model-path "$MODEL" --distinct
python tests/test_in_batch_prefix.py -v
```

默认 Prefill 优先。下表取每项指标的 12 轮中位数，B 至 H 的 TTFT 先在每轮内求平均。首个间隔指 A 生成第 1 个和第 2 个 token 之间的时间，吞吐量按 64 个输出 token 除以整批耗时计算。

| 策略 | A 的 TTFT（ms） | B 至 H 的 TTFT（ms） | A 首个间隔（ms） | 整批耗时（ms） | 输出 token/s |
|---|---:|---:|---:|---:|---:|
| `off` | 261.57 | 261.57 | 5.77 | 302.02 | 211.91 |
| `defer` | 35.66 | 72.55 | 42.07 | 109.20 | 586.08 |
| `in_batch` | 68.63 | 68.63 | 5.18 | 105.42 | 607.09 |

分轮时 A 能先输出第一个 token，随后要等 B 至 H 完成 Prefill 才能继续。同批时，A 要等整批 Prefill 完成才有第一个输出，下一轮就能继续生成。此负载下，同批相比分轮的输出吞吐量提高约 3.6%。切到 Decode 优先，两者分别为 601.25 和 577.20 token/s。

用 `--distinct` 改变每条请求的首个 token 后，三种策略都计算 16,384 个输入 token，吞吐量分别为 210.00、211.05 和 211.28 token/s，没有观察到稳定收益。以上三组共 864 条正式测量请求，输出 token ID 均与逐条独立贪心推理一致。结果限于本机单卡、该模型和上述合成输入。

### 额外验证中的输出差异

另测 8 条请求，包含混合调度、分块和多级共享。后两组各有一条请求在第 3 个输出与独立推理不同。两条请求的候选 ID 197 和 198 单独推理时 BF16 分数同为 10.25，组批后分别为 10.1875 和 10.25，最高分对应的 token 随之改变。关闭同批共享后，改变批次大小也能复现最高分变化。

为检查是否读错了共享块，在两组中保持批次、计算量和调度顺序不变，每层写入后将公共 KV 复制到独立的物理块，修改读取方的块表让它访问副本。两组所有采样前的分数和输出 token 都与直接读共享块逐项相同。跨批次的贪心推理仍可能有数值差异，不能由上面的 864 条记录推断任意输入都逐 token 一致。
