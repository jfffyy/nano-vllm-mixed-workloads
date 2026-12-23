// g++ 将此文件编译成共享库。NVRTC 单独编译 kv_copy.cu。
#include <cuda.h>
#include <nvrtc.h>
#include <exception>
#include <string>
#include <vector>

namespace {
// ctypes 收到空指针表示成功。失败时把错误信息交回 Python。
const char* driver_error(CUresult result) {
    if (result == CUDA_SUCCESS) return nullptr;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    return message ? message : "CUDA driver error";
}

struct Program {
    nvrtcProgram ptr = nullptr;
    ~Program() { if (ptr) nvrtcDestroyProgram(&ptr); }
};
}  // namespace

// 每个设备按需加载不同的复制宽度，模块随 PyTorch 的 CUDA 上下文释放。
extern "C" const char* load_copy_kv(const char* source, const char* arch, CUfunction* fn) {
    static thread_local std::string error;
    try {
        Program program;
        auto rc = nvrtcCreateProgram(&program.ptr, source, "kv_copy.cu", 0, nullptr, nullptr);
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        const char* options[] = {arch};
        rc = nvrtcCompileProgram(program.ptr, 1, options);
        size_t size = 0;
        if (rc != NVRTC_SUCCESS) {
            if (nvrtcGetProgramLogSize(program.ptr, &size) != NVRTC_SUCCESS || size <= 1)
                return nvrtcGetErrorString(rc);
            error.resize(size);
            if (nvrtcGetProgramLog(program.ptr, error.data()) != NVRTC_SUCCESS)
                return nvrtcGetErrorString(rc);
            return error.c_str();
        }
        rc = nvrtcGetCUBINSize(program.ptr, &size);
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        std::vector<char> binary(size);
        rc = nvrtcGetCUBIN(program.ptr, binary.data());
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        CUmodule module;
        auto status = cuModuleLoadData(&module, binary.data());
        if (status != CUDA_SUCCESS) return driver_error(status);
        status = cuModuleGetFunction(fn, module, "copy_kv");
        if (status != CUDA_SUCCESS) cuModuleUnload(module);
        return driver_error(status);
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}

// Python 调用这个 CPU 函数。缓存池和 tasks 的显存都由 PyTorch 管理。
extern "C" const char* launch_copy_kv(
    CUfunction fn, void* cache, void* scales, const void* tasks, int scale_units_per_token,
    int block_size, int units_per_token, int num_blocks,
    int max_count, int num_layers, int num_tasks,
    int prefix_blocks, int threads, CUstream stream
) {
    // 空批已在 Python 返回。prefix_blocks 为 0 时沿用原来的三维 Grid。
    const int grid_x = prefix_blocks > 0 ? prefix_blocks
        : (1LL * max_count * units_per_token + threads - 1) / threads;
    const int grid_y = 2 * num_layers;
    const int grid_z = prefix_blocks > 0 ? 1 : num_tasks;
    // 每个线程块分担一段连续的 scale。向上取整保证整批线程块能覆盖所有 scale。
    int scale_units_per_block =
        (1LL * threads * scale_units_per_token + units_per_token - 1) / units_per_token;
    // 驱动从各参数的地址读取参数值，顺序与 copy_kv 的形参一致。
    void* args[] = {&cache, &tasks, &block_size, &units_per_token, &num_blocks, &num_tasks,
                    &scales, &scale_units_per_token, &scale_units_per_block};
    return driver_error(cuLaunchKernel(fn, grid_x, grid_y, grid_z, threads, 1, 1,
                                       0, stream, args, nullptr));
}
