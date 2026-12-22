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

// 只搬运原始位。uint4 一次复制 8 个 FP16/BF16 元素，标量版本一次复制 1 个。
#ifdef KV_COPY_VEC16
using CopyUnit = uint4;
#else
using CopyUnit = unsigned short;
#endif

// cache 展平为 [2 * num_layers, num_blocks, block_size, units_per_token]。
extern "C" __global__ void copy_kv(
    CopyUnit* cache, const CopyTask* tasks,
    int block_size, int units_per_token, int num_blocks, int num_tasks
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
    int src = task.src;
    int dst = task.dst;
    int count = task.count;

    // 两种 Grid 都从当前任务的首个复制单元开始计数。
    int tid = local_block * blockDim.x + threadIdx.x;
    if (tid >= count * units_per_token) return;

    // 偏移量和线程下标都以 CopyUnit 为单位。
    long long block_stride = 1LL * block_size * units_per_token;
    long long layer_stride = 1LL * num_blocks * block_stride;
    auto layer_ptr = cache + blockIdx.y * layer_stride;
    const CopyUnit* src_ptr = layer_ptr + src * block_stride;
    CopyUnit* dst_ptr = layer_ptr + dst * block_stride;

    dst_ptr[tid] = src_ptr[tid];
}
