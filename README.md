# 面向长短请求混跑的单卡 LLM 推理优化（基于 nano-vLLM）

短请求 A 刚生成第一个 token，这时来了一个输入长度为 2,048 的长请求 B。每轮最多处理 512 个 token。**A 什么时候能拿到第二个 token？**

在 [原版 nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 上，A 连续等了 4 轮。虽然 B 的输入已经分块，调度器每轮仍然优先处理 Prefill，直到第 5 轮才轮到 A 继续生成。

| B 到达后的调度轮次 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---|---|---|---|---|
| 原版实测 | B × 512 | B × 512 | B × 512 | B × 512 | A × 1 |
| 本项目开启混合调度 | **A × 1** + B × 511 | B × 512 | B × 512 | B × 512 | B × 1 |

这次回放中 A 只需再生成 1 个 token。混合调度让 A 提前 4 轮完成，B 的首个 token 则晚一轮生成。**这个项目研究如何在单张 GPU 上分配计算预算和 KV Cache，兼顾短请求的生成间隔、长请求的首 token 延迟和整体吞吐量。**

[复现双请求实验](docs/experiments.md#replay) · [查看分块采样对照](docs/experiments.md#sampling) · [回放在线负载](docs/experiments.md#online)

## 当前进展

开启 `decode_first=True` 后，[调度器](nanovllm/engine/scheduler.py) 先为 Decode 分配预算，再用剩余位置处理 Prefill。[执行器](nanovllm/engine/model_runner.py) 按 `StepPlan` 把两类请求合成一次前向，只对需要采样的行计算 logits，并按请求顺序回填结果。含 Prefill 的批次走 Eager，纯 Decode 可回放 CUDA Graph。

在 RTX 5070 Ti 上用 Qwen3-0.6B 回放短、长、短三条请求。保持 CUDA Graph 开启，在同一进程内交替切换调度策略。下表为 [10 对回放](docs/experiments.md#paired) 各项指标的中位数。

| 指标 | 默认调度 | 混合调度 |
|---|---:|---:|
| 首个短请求的最长输出间隔 | 75.91 ms | 30.24 ms |
| 长请求首 token 延迟 | 63.02 ms | 109.46 ms |
| 总输出吞吐量 | 463.70 token/s | 432.09 token/s |

这一轮中，首个短请求的最长停顿缩短了 60.2%，长请求首 token 延迟增加了 73.7%。再测 10 对时，这两项变化方向相同，吞吐量则从首轮下降 6.8% 变为小幅上升 2.1%。这组小样本还无法确定吞吐量的变化方向。

### 为即将跨块的 Decode 预留 KV 空间

在混合调度下可设置 `enable_kv_reservation=True`，默认关闭。调度器在接纳新请求前，为下一步需要新块的 Decode 留出空间。能在本轮生成最后一个 token 的请求可以临时使用这些块。

[三块池对照](docs/experiments.md#reservation)中，预留让 B 避免了一次抢占，也让它多等了两步。开启 CUDA Graph 时输出吞吐量上升，Eager 下则下降。两种模式中 B 的首 token 延迟都增加了。

### 在一次 Prefill 中共享公共前缀

多条请求同时到达时，默认的 `prefix_sharing="defer"` 会让后续请求等首条请求写完公共前缀。设置 `LLM(model_path, prefix_sharing="in_batch")` 后，同一批内只由一条请求写入公共块，其他请求通过块表读取它们，只计算各自的后缀。`"off"` 关闭本轮新前缀的共享，三种模式都能复用之前已写完的 KV。

[8 条请求的对照实验](docs/experiments.md#prefix-sharing)中，分轮和同批复用都只需计算 3,840 个输入 token。同批复用将首条请求前两个输出的间隔从 42.07 ms 缩短到 5.18 ms，但它等到首个输出的时间从 35.66 ms 增加到 68.63 ms。

### 一次 Prefill 生成多个候选回答

`SamplingParams(n=3, temperature=0.8)` 为每条输入生成三个回答，默认 `n=1`。也可以在 [example.py](example.py) 中用 `python example.py --model-path "$MODEL" --n 3` 体验。调用 `llm.generate(prompts, sampling_params)` 时，结果按输入顺序平铺，每条结果仍包含 `text` 和 `token_ids`。两条输入都设为 3 时，前三条结果属于第一条输入，后三条属于第二条。

首轮采样复用同一行 logits。原请求保留第一个候选，另外两个分支共享它的 KV。后续写入时，只复制共享尾块中已经写入的部分，完整块继续共享。遇到 EOS 的分支可以单独结束。采样允许重复，`temperature=0` 时各分支采用贪心选择。

写时复制默认使用 `cow_backend="torch"`，逐个任务调用 PyTorch 的 `.copy_()`。另有两种 CUDA 后端，每轮有复制任务时只启动一次复制内核。两者都支持连续的 FP16 和 BF16 缓存，首次使用需要 C++ 编译器、CUDA 头文件和 NVRTC。

| `cow_backend` | 如何分配 CUDA 线程块 |
|---|---|
| `cuda` | 用最长任务确定每个任务的线程块数，Z 轴选择任务。短任务中越界的线程直接返回。 |
| `cuda_prefix` | CPU 分别计算每个任务的线程块数并求前缀和。每个线程块由线程 0 二分查找任务编号，全块通过共享内存读取结果。 |

例如每个线程块能复制 2 个 token 时，长度为 `[3, 5, 4]` 的任务需要 `[2, 3, 2]` 个线程块。前缀和为 `[0, 2, 5, 7]`，前三项和任务一起上传，最后一项决定 Grid X 的大小。这样每层的 K、V 各用 7 个线程块，原方案各用 9 个。前缀和版本增加了任务打包、二分查找和块内同步的开销，实际延迟取决于任务分布。

CUDA 复制器在初始化时选择复制宽度。对于 FP16 和 BF16，当缓存首地址按 16 字节对齐，且每个 token 的 KV 头数与头维度的乘积能被 8 整除时，每个线程用 `uint4` 复制 16 字节。其他情况每个线程复制 2 字节。可在同一模型上切换后端对比输出。

```bash
python example.py --model-path "$MODEL" --n 3 --temperature 0 --cow-backend torch
python example.py --model-path "$MODEL" --n 3 --temperature 0 --cow-backend cuda
python example.py --model-path "$MODEL" --n 3 --temperature 0 --cow-backend cuda_prefix
```

运行 `python tests/test_cuda_kv_copy.py` 检查逐位一致性。用 `python bench_kv_copy.py --rounds 36 --output .cache/kv_copy.csv` 对照六种任务分布。脚本采用 Qwen3-0.6B 的 KV 形状，无需模型权重。计时覆盖单批复制的 CPU 准备、上传、GPU 执行和等待完成，不含编译、预热或模型前向。

#### INT8 分页缓存与写时复制原型

[分页读写](nanovllm/kernels/kv_quant.py)为每层、每个 token 的每个 K/V 头单独保存一个 FP32 scale。调用 `CudaBlockCopier(int8_cache, max_num_seqs, scale_cache=scales, use_prefix=True)` 后，`copy_blocks(tasks)` 在一次内核启动中复制 INT8 数据和对应的 scale。两池形状分别为 `[2, L, P, B, H, D]` 和 `[2, L, P, B, H, 1]`。复制器按 scale 首地址和每个 token 的字节数选择 16、8 或 4 字节的复制宽度。例如每卡 2 个 KV 头、地址按 8 字节对齐时，一个 `uint2` 恰好复制一个 token 的两个 scale，无需补齐。

运行 `python tests/test_kv_quant.py` 验证分页读写，运行 `python tests/test_cuda_kv_copy.py` 验证复制后的前缀与独立追加。当前 INT8 原型独立于模型前向，切换 `cow_backend` 不会启用 INT8 推理。

### 跳过中间分块的词表投影和采样

在 RTX 5070 Ti 上用 Qwen3-0.6B 做单请求对照，输入 2,048 个 token，每轮预算 512，贪心生成 1 个 token。

| 每个请求的统计 | [优化前 `a665110`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/a665110c1b9e23890d2d68646aecb8ea8717c5dc) | [优化后 `593501a`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/593501ada60eb72e59fc3b1d7d0596a4e39059d5) |
|---|---:|---:|
| Transformer 前向次数 | 4 | 4 |
| LM Head 调用次数 | 4 | 1 |
| 采样器调用次数 | 4 | 1 |
| 输出 token ID | 291 | 291 |

前三轮要预测的 token 都已经包含在输入中。[ModelRunner](nanovllm/engine/model_runner.py) 仍计算并写入 KV，只有整批请求都还没读完输入时，才跳过词表投影和采样。5 组输入长度的输出 ID 均与优化前一致。

单独跳过采样减少了中间分块的计算。保留原有调度顺序时，双请求复测中的 A 仍要等 4 轮。

## 快速复现

以下命令适用于配有 NVIDIA GPU 的 Linux 或 WSL2 环境。使用 Python 3.10–3.12，先安装与 CUDA 匹配的 PyTorch 和 FlashAttention 2。具体版本见[实验环境](docs/experiments.md)。

```bash
git clone https://github.com/jfffyy/nano-vllm-mixed-workloads.git
cd nano-vllm-mixed-workloads
python -m pip install -e .
export MODEL="$HOME/models/Qwen3-0.6B"
hf download Qwen/Qwen3-0.6B --local-dir "$MODEL"
python bench_online.py --cuda-graph --output .cache/default.json
python bench_online.py --cuda-graph --decode-first --output .cache/mixed.json
python tests/test_chunked_prefill.py
```

已有模型时，将 `MODEL` 指向本地模型目录并跳过下载。

- `bench_online.py` 按 0、10、20 ms 回放短、长、短三条请求，预期共生成 144 个 token，记录 141 个相邻生成间隔。它与页首按调度轮次注入 B 的双请求实验分开计量。
- `test_chunked_prefill.py` 中，查看 `prompt=2048` 对应的 4 行。前三行应为 `logits=[] calls=0`，最后一行应为 `calls=1 sampled=1 appended=1`。

## 后续优化与验证计划

| 方向 | 要验证的问题 | 对照指标 |
|---|---|---|
| Prefill 分块大小 | 不同的 token 预算如何改变短请求停顿与长请求等待时间？ | 分长短请求统计首 token 延迟（TTFT）、生成间隔（ITL）和输出吞吐量 |
| KV Cache 管理 | 复用前缀查找结果能省下多少重复计算？ | 哈希调用次数、块分配耗时、前缀命中长度 |
| Triton 算子融合 | 把残差加法和 RMSNorm 合并后，相比已有编译版能节省多少时间？ | 数值误差、算子耗时、端到端吞吐量 |
| INT8 KV Cache 原型 | 计入量化参数和反量化开销后，固定显存能多容纳多少请求？ | 实际显存、注意力误差、并发容量和 ITL |
| 异步流式服务 | 客户端取消长请求后，能否回收 KV 块并继续服务其他请求？ | 首次返回有效文本的时间、取消后剩余活跃块数 |

## 代码来源

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 开发，保留 [MIT 许可](LICENSE)。原版基线固定为 `bb823b3`，已有分块 Prefill、前缀缓存和 CUDA Graph。分块采样对照使用本仓库的两个开发版本。当前公开的实验结果限于 Qwen3-0.6B 单卡。

更多入口见 [生成示例](example.py)、[与 Hugging Face 的数值对照](tests/test_accuracy.py) 和 [Prefill / Decode 性能分析](tests/profile_step.py)。
