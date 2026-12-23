// 与 Python 上传的 int32 任务行一一对应。前缀和版本额外携带起始线程块。
struct CopyTask {
    int src;
    int dst;
    int count;
#ifdef KV_COPY_PREFIX
    int first_block;
#endif
};
#ifdef KV_COPY_PREFIX
static_assert(sizeof(CopyTask) == 16, "CopyTask must match four int32 values");

// 找到最后一个 first_block <= x 的任务。相邻任务的起点严格递增。
__device__ int find_task(const CopyTask* tasks, int num_tasks, int x) {
    int left = 0, right = num_tasks - 1;
    while (left < right) {
        int mid = left + (right - left + 1) / 2;
        if (tasks[mid].first_block <= x)
            left = mid;
        else
            right = mid - 1;
    }
    return left;
}
#else
static_assert(sizeof(CopyTask) == 12, "CopyTask must match three int32 values");
#endif

// 只搬运原始位。INT8 总是带有配套的 scale 池，标量回退时每次复制 1 字节。
#ifdef KV_COPY_VEC16
using CopyUnit = uint4;
#elif KV_COPY_SCALE_BYTES
using CopyUnit = unsigned char;
#else
using CopyUnit = unsigned short;
#endif

#if KV_COPY_SCALE_BYTES == 16
using ScaleUnit = uint4;
#elif KV_COPY_SCALE_BYTES == 8
using ScaleUnit = uint2;
#else
using ScaleUnit = unsigned int;
#endif

// 两个池的物理块号相同，步幅分别用各自的复制单元计算。
template <typename Unit>
__device__ __forceinline__ void copy_unit(
    Unit* pool, const CopyTask& task, int num_blocks, int block_size,
    int units_per_token, long long idx
) {
    long long block_stride = 1LL * block_size * units_per_token;
    auto layer = pool + blockIdx.y * (num_blocks * block_stride);
    layer[task.dst * block_stride + idx] = layer[task.src * block_stride + idx];
}

extern "C" __global__ void copy_kv(
    CopyUnit* cache, const CopyTask* tasks,
    int block_size, int units_per_token, int num_blocks, int num_tasks,
    ScaleUnit* scales, int scale_units_per_token, int scale_units_per_block
) {
#ifdef KV_COPY_PREFIX
    // 一个线程查找任务，整个线程块共享结果。越界退出必须放在同步之后。
    __shared__ int task_id;
    if (threadIdx.x == 0)
        task_id = find_task(tasks, num_tasks, blockIdx.x);
    __syncthreads();
    CopyTask task = tasks[task_id];
    int local_block = blockIdx.x - task.first_block;
#else
    // z 选择任务，同一个 z 下的所有 x 和 y 使用相同的任务参数。
    CopyTask task = tasks[blockIdx.z];
    int local_block = blockIdx.x;
#endif
    // 分别判断两个池的边界，不能因为某线程没有 KV 数据就跳过它的 scale。
    int tid = local_block * blockDim.x + threadIdx.x;
    if (tid < task.count * units_per_token)
        copy_unit(cache, task, num_blocks, block_size, units_per_token, tid);

#if KV_COPY_SCALE_BYTES
    // 例如 2 个 KV 头时，每个 token 的两个 FP32 scale 用一个 uint2 复制。
    long long first = 1LL * local_block * scale_units_per_block;
    for (int i = threadIdx.x; i < scale_units_per_block; i += blockDim.x) {
        long long idx = first + i;
        if (idx < task.count * scale_units_per_token)
            copy_unit(scales, task, num_blocks, block_size, scale_units_per_token, idx);
    }
#endif
}
