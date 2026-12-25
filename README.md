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

开启 `decode_first=True` 后，[调度器](nanovllm/engine/scheduler.py) 先为 Decode 分配预算，再用剩余位置处理 Prefill。[执行器](nanovllm/engine/model_runner.py) 按 `StepPlan` 把两类请求合成一次前向，只对需要采样的行计算 logits，并按请求顺序回填结果。含 Prefill 的批次走 Eager，默认浮点缓存下的纯 Decode 可回放 CUDA Graph。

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

写时复制默认使用 `cow_backend="torch"`，逐个任务调用 PyTorch 的 `.copy_()`。另有两种 CUDA 后端，每轮有复制任务时只启动一次复制内核。两者都支持连续的 FP16、BF16 和带 scale 的 INT8 缓存，首次使用需要 C++ 编译器、CUDA 头文件和 NVRTC。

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

### 在推理引擎中使用 INT8 KV Cache

默认 `kv_cache_dtype="auto"` 沿用模型精度。用 `LLM(model_path, kv_cache_dtype="int8")` 可以只量化 KV 缓存，权重与 Q 保持 BF16。当前要求 `head_dim=128`，每个 KV 头对应 1 到 32 个 Q 头，每张卡分得完整的 KV 头。已在单卡验证。首次使用需要 Triton、C++ 编译器、CUDA 头文件和 NVRTC。

```bash
python example.py --model-path "$MODEL" --kv-cache-dtype int8 --n 2 --cow-backend cuda_prefix
python bench_online.py --model-path "$MODEL" --kv-cache-dtype int8 --decode-first
python bench_kv_engine.py --model-path "$MODEL" --rounds 5 --blocks 64 --output .cache/kv_engine
python -m unittest discover -s tests
```

1. 每层先用 [Triton 内核](nanovllm/kernels/kv_cache_int8.py) 将本轮的 K 和 V 量化，分别写入物理页和 scale 池。没有历史缓存的 Prefill 直接使用当前 BF16 输入做注意力计算。
2. 分块 Prefill、命中前缀和混合调度需要历史 KV。[执行器](nanovllm/engine/model_runner.py) 对本轮涉及的物理页去重并重映射块表。每层临时还原有效位置，交给 FlashAttention 计算。所有层共享页号映射。
3. 纯 Decode 由 [Attention](nanovllm/layers/attention.py) 直接调用多请求 INT8 Split-KV，每轮只准备一次分段任务表。由于任务地址和 Grid 可能随请求变化，INT8 当前自动使用 Eager。
4. 多候选分支写入共享尾块时，三种 `cow_backend` 都会一起复制 KV 数据和对应的 scale。两个选项可以独立设置。

默认按显存预算自动分配块，INT8 会为分段表、工作区和一层临时 BF16 页留出空间。显式指定正整数 `num_kvcache_blocks` 可以固定两条路径的物理块数，超出预算会报错。自动分配可能把节省的空间用于容纳更多块。

#### 端到端生成实测

RTX 5070 Ti 单卡，PyTorch 2.8.0+cu128。每组独立进程，64 个物理块，每块 256 个 token。用 `bench_kv_engine.py` 预热后测 5 轮，按耗时中位数计算吞吐量。4B 的 `--gpu-memory-utilization` 设为 0.90。混合输入长 128、512、1024、2048，每条生成 32 个 token。计时包含 Prefill 和 Decode。峰值取三个计时场景中最高的 PyTorch 已分配显存，单位与 KV 池均为 MiB。

| 模型 | 执行方式 | KV 池含 scale | 峰值 | 混合输出 token/s | 同上下文 Top-1 一致 | 贪心输出完全一致 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | BF16 Eager | 1792 | 3013.1 | 218.54 | 192/192 | 6/6 |
| Qwen3-0.6B | INT8 Eager | 924 | 2149.6 | 170.76 | 177/192 | 2/6 |
| Qwen3-0.6B | BF16 Graph | 1792 | 3021.2 | 757.16 | 192/192 | 6/6 |
| Qwen3-4B | BF16 Eager | 2304 | 10222.6 | 137.97 | 192/192 | 6/6 |
| Qwen3-4B | INT8 Eager | 1188 | 9106.6 | 99.38 | 188/192 | 3/6 |
| Qwen3-4B | BF16 Graph | 2304 | 10230.7 | 174.21 | 192/192 | 6/6 |

两个模型的缓存池均节省 48.44%。权重仍使用 BF16，因此整体峰值降幅更小。在这组负载上，INT8 的吞吐量低于 BF16 Eager。BF16 Graph 展示默认路径的表现。两项一致性都以同模型的 BF16 Eager 为参照。前者在同一文档的六个片段上逐步喂入相同原文，后者比较六条问答最多 48 个输出 token 的完整 ID 序列。样本仅用于检查生成差异，不能用作通用准确率。


#### INT8 分页缓存与写时复制

[分页读写](nanovllm/kernels/kv_quant.py)为每层、每个 token 的每个 K/V 头单独保存一个 FP32 scale。调用 `CudaBlockCopier(int8_cache, max_num_seqs, scale_cache=scales, use_prefix=True)` 后，`copy_blocks(tasks)` 在一次内核启动中复制 INT8 数据和对应的 scale。两池形状分别为 `[2, L, P, B, H, D]` 和 `[2, L, P, B, H, 1]`。复制器按 scale 首地址和每个 token 的字节数选择 16、8 或 4 字节的复制宽度。例如每卡 2 个 KV 头、地址按 8 字节对齐时，一个 `uint2` 恰好复制一个 token 的两个 scale，无需补齐。

运行 `python tests/test_kv_quant.py` 验证分页读写，运行 `python tests/test_cuda_kv_copy.py` 验证复制后的前缀与独立追加。运行 `python tests/test_int8_engine.py` 检查引擎接入、显存预算和混合读写。

#### 单请求 INT8 Split-KV Attention

[`int8_decode_attention`](nanovllm/kernels/kv_attention.py) 接收一层的 BF16 Q、已经写入当前 token 的 INT8 K/V 池、两个 FP32 scale 池、一维 INT32 块表和有效长度。Q 和输出的形状为 `[Q 头数, 128]`。K/V 池首地址需按 16 字节对齐。单请求接口可单独测试，引擎统一使用下文的多请求入口。

[`split_kv`](nanovllm/kernels/kv_attention.cu) 按 KV 头和序列分段启动线程块。同组 Q 头共享反量化后的 K/V，每个 Warp 逐批计算注意力分数，在线更新最大分数、分母和 128 维分子。第二个内核 `merge_kv` 先统一各段的最大分数，再修正分子、分母并归一化。

- `split_size` 是一个 CUDA Block 负责的最大 token 数，独立于 KV 物理页大小。第一阶段启动 `KV 头数 × ceil(序列长度 / split_size)` 个 Block。切得越短，可并行的 Block 越多，第二阶段需要合并的结果也越多。临时工作区占用 `Q 头数 × ceil(序列长度 / split_size) × 130 × 4` 字节。
- `tile_size` 是每个 Warp 每轮处理的位置数，可选 4、8、16 或 32。较大的 TILE 能减少块内同步轮数，但可能增加寄存器和共享内存用量。每种版本首次使用时通过 NVRTC 编译，此后在进程内复用。
- 两个参数默认均为 `None`。[`select_attention_config`](nanovllm/kernels/kv_attention.py) 根据 GQA 分组和输入长度设定目标 Block 数，从 16、32、64、128、256 中选择让实际 Block 数最接近目标的段长，再根据分组、实际 Block 数和有效段长选择 TILE。例如 `select_attention_config(2, 8, 8192)` 返回 `(128, 8)`，第一阶段有 `8 × 64 = 512` 个 Block。选择结果按输入参数缓存。
- 只传 `split_size=256` 可复现上一版自动选择 TILE 的策略。只传 `tile_size=8` 时仍会自动选择段长。也可同时固定两项。自动策略使用 RTX 5070 Ti 的经验阈值，运行时不会逐个试跑。换卡后可用下面的最后一条命令重新比较。

```bash
python tests/test_cuda_kv_attention.py
python bench_kv_attention.py --model-path "$MODEL"
python bench_kv_decode.py --model-path "$MODEL" --output .cache/day18/decode.csv
python bench_kv_decode.py --model-path "$MODEL" --lengths 4096 8192 --split-sizes auto 256 128 64 32 16 --tile-sizes auto 4 8 16 32 --output .cache/day18/joint.csv
```

第一个脚本无需权重。后两个脚本默认使用 Qwen3-0.6B，分别检查量化误差和单层注意力耗时。Decode 基准从一次完整的因果 Prefill 取各前缀最后一个位置的 Q 和对应 K/V，对比 BF16 分页 FlashAttention、Triton 反量化后调用 FlashAttention、融合的 INT8 Split-KV。CSV 的 `group_size`、`split_size` 和 `tile_size` 记录实际使用的 GQA 分组大小、段长和 TILE。计时覆盖 CUDA Graph 中的读取和计算，排除模型加载、KV 写入、Python 参数选择、编译和块表校验。它衡量的是单个算子的 GPU 耗时，端到端生成速度需要另外测量。

#### 多请求 Split 任务表

[`SplitTaskManager`](nanovllm/engine/split_task_manager.py) 在 CPU 上维护每个请求的分段及反向索引。删除任务时用数组尾部的任务填空，更新它的反向索引。同一位置被改写多次时只上传最终值。[`CudaSplitTable`](nanovllm/kernels/split_table.py) 在显存中保存这张表，供下方的多请求算子使用。

```python
from nanovllm.engine.split_task_manager import SplitTaskManager
from nanovllm.kernels.split_table import CudaSplitTable

manager = SplitTaskManager()
table = CudaSplitTable(manager, capacity=64)  # 容量按总段数计算
for seq_id, length in enumerate((128, 512, 2048, 8192)):
    manager.update_seq(seq_id, length, split_size=256)
active = table.sync()  # [43, 2]，每行存放请求编号和局部分段编号
manager.update_seq(1, 513, split_size=256)
active = table.sync()  # [44, 2]，复用同一块显存
```

一个管理器对应一张 GPU 表。每轮维护完任务后调用一次 `sync()`，返回的视图供当轮各层使用。首次同步复制整表，只删除表尾时直接缩短视图。其余更新按全量的每行 8 字节和增量的每行 12 字节估算。预计节省超过 `min_saved_bytes` 时，上传改动并启动 [Scatter 内核](nanovllm/kernels/split_table.cu)。默认阈值为 4096 字节，来自 WSL 上的 RTX 5070 Ti 测试。传入 `min_saved_bytes=0` 可在小表上观察增量路径。

运行 `python tests/test_split_task_manager.py` 和 `python tests/test_cuda_split_table.py` 分别验证 CPU 索引和 GPU 同步。

#### 多请求 INT8 Split-KV Attention

[`Int8DecodeBatch`](nanovllm/kernels/kv_batch.py) 在每轮 Decode 开始前调用一次 `prepare`，然后每层调用一次 `run`。同一批的请求共用一个段长，默认根据这批请求的实际长度自动选择。通过 `batch.split_size` 和 `batch.num_splits` 查看本轮段长和总段数。传入 `prepare(..., split_size=256)` 可复现上一版策略。TILE 由 `run` 按实际 Block 数和 GQA 分组选择，也可通过 `tile_size=8` 固定。选择 INT8 后，`LLM.generate` 的纯 Decode 批次调用这个入口。

```python
from nanovllm.kernels.kv_batch import Int8DecodeBatch

batch = Int8DecodeBatch(capacity=128, kv_heads=8, group_size=2)
batch.prepare([27, 40, 3, 999], [128, 512, 2048, 8192])
assert (batch.split_size, batch.num_splits) == (128, 85)
# q 和输出为 [4, Q 头数, 128]，block_table 为 [4, 每行页数]，两者行序与 prepare 相同。
out = batch.run(q, k_cache, v_cache, k_scale, v_scale, block_table)
```

每个候选段长 `s` 对应的第一阶段 Block 数为 `kv_heads × sum(ceil(length / s))`。每条请求单独向上取整，末尾不足一段也需要独立计算。`kv_heads` 是每卡 KV 头数，`group_size` 是每个 KV 头对应的 Q 头数。两者只用于调度估计，默认值 8 和 2 对应单卡 Qwen3-0.6B。其他模型应按实际分组传入，例如单卡 Qwen3-4B 使用 8 和 4。

上例按 128 切段时四行分别有 1、4、16、64 段，共 680 个 Block。固定 256 时有 43 段，共 344 个 Block。两者距离本例的目标 512 都差 168，优先选择并行度较高的一侧。如果任务表只能容纳 64 段，自动选择会跳过 128，改用 256。更多分段也会增加合并开销和工作区用量。工作区大小为 `Q 头数 × 总段数 × 130 × 4` 字节。

自动选择使用 RTX 5070 Ti 上的经验规则。常规候选为 16、32、64、128、256，较大的 GQA 分组在低并发下还会尝试 512。单请求沿用单请求选择函数。容量不足时会延长分段，至少须为每条请求预留一个槽位。手动指定的段长不会被更改，超出容量会报错。总段数受 Grid Y 限制，最多 65535。

请求编号映射到可复用的槽位，槽位再映射到当前输入行。即使交换删除改变了任务顺序，`split_kv` 也会按各行起点加上局部段号写入工作区。`merge_kv` 按行合并，输出顺序与 Q 一致。应在同一 CUDA 流上准备和执行。CUDA Graph 仅在本轮元数据有效时重放，重新调用 `prepare` 后需要重新捕获。

运行 `python tests/test_cuda_kv_batch.py` 对照 FP32 参考计算。运行 `python bench_kv_batch.py --model-path "$MODEL" --split-size auto` 对比逐请求、固定 256 和自动段长。也可传 `--split-size 128` 测试一个指定值。测量使用同一篇文档的不同前缀，给每条请求分配独立的物理页。CSV 的 `speedup_vs_256` 为固定段长 256 的 GPU 耗时除以本轮方案耗时，实际配置相同时共用一条计时。`prepare_us` 和 `fixed_prepare_us` 单独记录分段映射不变时每轮准备与同步的耗时。GPU 计时排除准备、写入 KV 和页号校验，无法直接推算端到端生成速度。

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
| INT8 KV Cache | 计入量化参数和反量化开销后，固定显存能多容纳多少请求？ | 实际显存、注意力误差、并发容量和 ITL |
| 异步流式服务 | 客户端取消长请求后，能否回收 KV 块并继续服务其他请求？ | 首次返回有效文本的时间、取消后剩余活跃块数 |

## 代码来源

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 开发，保留 [MIT 许可](LICENSE)。原版基线固定为 `bb823b3`，已有分块 Prefill、前缀缓存和 CUDA Graph。分块采样对照使用本仓库的两个开发版本。当前公开的实验结果限于 Qwen3-0.6B 单卡。

更多入口见 [生成示例](example.py)、[与 Hugging Face 的数值对照](tests/test_accuracy.py) 和 [Prefill / Decode 性能分析](tests/profile_step.py)。
