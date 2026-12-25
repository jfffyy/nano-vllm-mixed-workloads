// Decode。一个 Warp 负责一个 Q 头，lane i 累加输出的 i、i+32、i+64、i+96 维。
#include <cuda_bf16.h>
#include <math_constants.h>

using bf16 = __nv_bfloat16;
constexpr unsigned FULL = 0xffffffffu;
constexpr int DIM = 128;
constexpr int ROW = DIM + 2;  // 每个 [Q 头, Split] 保存 max、分母和未归一化的分子
constexpr int TILE = KV_TILE;  // 由 Python 按当前设备上的 Q/KV 头数选择，NVRTC 编译时固定
static_assert(TILE == 4 || TILE == 8 || TILE == 16 || TILE == 32, "invalid KV_TILE");
constexpr int LANES = 32 / TILE;  // 组内归约点积，组间归约最大值
constexpr int VEC = 16;  // 16 个 INT8 正好装入一个 int4
// TILE 为 16、32 时 LANES 只有 2、1。每行仍要按 4 个 float 对齐才能写 float4。
constexpr int STRIDE = DIM + (LANES < 4 ? 4 : LANES);
static_assert(STRIDE % 4 == 0 && VEC % 4 == 0, "unaligned float4 store");

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        x += __shfl_down_sync(FULL, x, step);
    return __shfl_sync(FULL, x, 0);
}

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        x = fmaxf(x, __shfl_down_sync(FULL, x, step));
    return __shfl_sync(FULL, x, 0);
}

// 与 read_kv_cache(..., dtype=torch.bfloat16) 的舍入位置一致，后续用 FP32 累加。
__device__ __forceinline__ float dequant(signed char code, float scale) {
    return __bfloat162float(__float2bfloat16_rn(float(code) * scale));
}

// 一次从显存读 16 个 INT8，按 float4 写入已对齐的共享内存。
__device__ __forceinline__ void restore(const signed char* src, float scale, float* dst) {
    const int4 packed = *reinterpret_cast<const int4*>(src);
    const signed char* bytes = reinterpret_cast<const signed char*>(&packed);
    #pragma unroll
    for (int i = 0; i < VEC; i += 4) {
        reinterpret_cast<float4*>(dst)[i / 4] = make_float4(
            dequant(bytes[i], scale), dequant(bytes[i + 1], scale),
            dequant(bytes[i + 2], scale), dequant(bytes[i + 3], scale));
    }
}

// Grid = [KV 头, Split]。同一组 Q 头共享一份 K/V，每次共同加载最多 TILE 个 token。
extern "C" __global__ void
#ifdef LARGE_GQA
__launch_bounds__(1024)
#endif
split_kv(
    const bf16* q, const signed char* k, const signed char* v,
    const float* k_scale, const float* v_scale, const int* table, float* workspace,
    int num_pages, int page_size, int length, int split_size, float softmax_scale,
    const int2* tasks, const int* slot_to_row, const int3* requests, int table_width
) {
    __shared__ __align__(16) float sk[TILE][STRIDE], sv[TILE][STRIDE];
    const int lane = threadIdx.x % 32;
    const int token_in_tile = lane / LANES;
    const int q_head = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int local_split = blockIdx.y;
    int output_split = local_split;
    if (tasks) {
        // 任务表允许交换删除。请求槽位稳定，本轮的 Q 和页表则按输入行排列。
        const int2 task = tasks[blockIdx.y];
        const int batch_row = slot_to_row[task.x];
        const int3 request = requests[batch_row];  // 有效长度、分段起点、分段数量
        length = request.x;
        local_split = task.y;
        output_split = request.y + local_split;
        q += 1LL * batch_row * gridDim.x * (blockDim.x / 32) * DIM;
        table += 1LL * batch_row * table_width;
    }
    const int start = local_split * split_size;
    const int end = start + min(split_size, length - start);
    float query[DIM / LANES], acc[4] = {};
    float maximum = -CUDART_INF_F, denom = 0.f;
    #pragma unroll
    for (int i = 0; i < DIM / LANES; ++i)
        query[i] = __bfloat162float(q[1LL * q_head * DIM + lane % LANES + i * LANES]);

    for (int pos = start; pos < end; ) {
        const int count = min(TILE, end - pos);
        // 每个 token 的 K、V 各有 8 个向量。手动指定大 TILE 时允许多轮加载。
        for (int idx = threadIdx.x * VEC; idx < count * DIM; idx += blockDim.x * VEC) {
            const int t = idx / DIM, d = idx % DIM;
            const int token = pos + t;
            const int physical = table[token / page_size];
            // 异步执行时也禁止非法页号成为裸指针偏移。
            if ((unsigned)physical >= (unsigned)num_pages) {
                for (int i = 0; i < VEC; ++i)
                    sk[t][d + i] = sv[t][d + i] = CUDART_NAN_F;
                continue;
            }
            const long long slot = 1LL * physical * page_size + token % page_size;
            const long long head = slot * gridDim.x + blockIdx.x;
            restore(k + head * DIM + d, k_scale[head], &sk[t][d]);
            restore(v + head * DIM + d, v_scale[head], &sv[t][d]);
        }
        __syncthreads();  // 所有 Warp 写完当前 tile 才能读。

        // 每组做 log2(LANES) 轮加法。尾部空组也参与 Shuffle，但分数为负无穷。
        float dot = 0.f;
        if (token_in_tile < count) {
            #pragma unroll
            for (int i = 0; i < DIM / LANES; ++i)
                dot += query[i] * sk[token_in_tile][lane % LANES + i * LANES];
        }
        #pragma unroll
        for (int step = LANES / 2; step; step >>= 1)
            dot += __shfl_xor_sync(FULL, dot, step);
        const float score = token_in_tile < count ? dot * softmax_scale : -CUDART_INF_F;

        // 同组分数相同，只需跨组求最大值。历史分子、分母每个 tile 修正一次。
        float next_max = fmaxf(maximum, score);
        #pragma unroll
        for (int step = 16; step >= LANES; step >>= 1)
            next_max = fmaxf(next_max, __shfl_xor_sync(FULL, next_max, step));
        const float alpha = __expf(maximum - next_max);
        const float weight = __expf(score - next_max);
        denom *= alpha;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[i] *= alpha;
        for (int t = 0; t < count; ++t) {
            const float w = __shfl_sync(FULL, weight, t * LANES);
            denom += w;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] += w * sv[t][lane + i * 32];
        }
        maximum = next_max;
        __syncthreads();  // 所有 Warp 读完才能覆盖。
        pos += count;
    }

    // 同一请求的部分结果在工作区连续，和任务的实际执行顺序无关。
    float* row = workspace + (1LL * q_head * gridDim.y + output_split) * ROW;
    if (lane == 0) {
        row[0] = maximum;
        row[1] = denom;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        row[2 + lane + i * 32] = acc[i];
}

// 一个 Warp 合并一个 Q 头。每 32 个 Split 广播一轮 alpha，尾轮所有 lane 仍然参与。
extern "C" __global__ void merge_kv(
    const float* workspace, void* output, int splits, int fp32_output, const int3* requests
) {
    const int lane = threadIdx.x;
    const float* rows = workspace + 1LL * blockIdx.x * splits * ROW;
    if (requests) {
        const int3 request = requests[blockIdx.y];
        rows += 1LL * request.y * ROW;
        splits = request.z;
    }
    float maximum = -CUDART_INF_F;
    for (int s = lane; s < splits; s += 32)
        maximum = fmaxf(maximum, rows[s * ROW]);
    maximum = warp_max(maximum);

    float denom = 0.f, acc[4] = {};
    for (int start = 0; start < splits; start += 32) {
        const int count = min(32, splits - start);
        float alpha = 0.f;
        if (lane < count) {
            const float* row = rows + (start + lane) * ROW;
            alpha = __expf(row[0] - maximum);
            denom += row[1] * alpha;
        }
        for (int j = 0; j < count; ++j) {
            const float a = __shfl_sync(FULL, alpha, j);
            const float* values = rows + (start + j) * ROW + 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] += a * values[lane + i * 32];
        }
    }
    const float inverse = 1.f / warp_sum(denom);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long d = (1LL * blockIdx.y * gridDim.x + blockIdx.x) * DIM + lane + i * 32;
        const float value = acc[i] * inverse;
        if (fp32_output) static_cast<float*>(output)[d] = value;
        else static_cast<bf16*>(output)[d] = __float2bfloat16_rn(value);
    }
}
