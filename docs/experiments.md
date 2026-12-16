# 单卡长短请求实验

[返回首页](../README.md) · [双请求回放](#replay) · [采样对照](#sampling) · [在线负载](#online)

在仓库根目录执行命令，先按 [README](../README.md) 准备环境并将 `MODEL` 设置为 Qwen3-0.6B 的绝对路径。对照命令通过 `git archive` 在临时目录展开固定提交，保留当前工作区。需要完整的 Git 历史。

| 条件 | 本次复现环境 |
|---|---|
| 硬件与系统 | 单张 RTX 5070 Ti，WSL2 |
| 软件 | Python 3.12.3，PyTorch 2.8.0+cu128，Triton 3.4.0，FlashAttention 2.8.3，Transformers 4.57.6 |
| 模型执行 | Qwen3-0.6B，单卡，关闭 CUDA Graph |
| 调度配置 | 每轮最多 512 个 token、8 条请求，最大序列长度 4,096，显存利用率参数 0.5 |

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

第 1～4 轮，A 的累计输出一直为 1。原版 [Scheduler.schedule](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) 选到 Prefill 请求后就返回，Decode 队列只能等待。首页的混合调度行是按每轮 512 个位置推算的目标。实际每轮耗时会随批次构成变化，轮次差不能直接换算成毫秒。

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
    D -->|有| E[词表投影与采样]
    D -->|无| F[更新 KV 进度]
    E --> F
    F --> G[返回已完成请求和本轮统计]
```

```bash
python tests/test_decode_budget.py
python bench_online.py --output run.json
```

脚本先预热，再按计划到达时间回放。A、B、C 输入分别为 64、2,048、64 个 token，输出长度固定为 64、16、64。默认依次在 0、10、20 ms 到达，加上 `--simultaneous` 可让三条请求同时到达。

- `requests` 保存每条请求的计划到达时间、实际入队时间和每个输出 token 的时间戳。首个时间戳减去计划到达时间得到 TTFT，相邻时间戳之差得到 ITL。
- `steps` 保存每轮 Prefill 和 Decode 的 token 数、空闲块数与抢占记录，可以用来定位生成停顿。
- `summary` 汇总 3 条请求的 144 个输出 token 和 141 个 ITL 样本。输出吞吐量用总输出数除以从首次计划到达到最后完成的秒数。

时间戳取自本地引擎的每轮返回时刻，不含 HTTP 传输或客户端渲染。这个三请求样例用于检查记录是否完整。评估尾延迟还需要重复实验，并对长短请求分别统计。
