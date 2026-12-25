// 对应 CPU 打包的三列 int32。目标表每行只保留后两列。
struct UpdateTask {
    int index;
    int seq_id;
    int local_split;
};
static_assert(sizeof(UpdateTask) == 12, "UpdateTask must match three int32 values");

extern "C" __global__ void scatter_splits(int2* table, const UpdateTask* updates, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    // i 是更新列表里的下标，task.index 才是写入任务表的位置。
    const UpdateTask task = updates[i];
    table[task.index] = make_int2(task.seq_id, task.local_split);
}
