"""为 Linux/WSL 上的 ctypes 接口构建共享库，缓存放在源码目录外。"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path


def _cuda_paths() -> tuple[Path, Path, Path]:
    # PyTorch 的 CUDA wheel 提供头文件和 NVRTC，WSL 无需另外安装 nvcc。
    try:
        import nvidia.cuda_nvrtc as nvrtc
        import nvidia.cuda_runtime as runtime

        rtc = Path(nvrtc.__path__[0])
        driver_include = Path(runtime.__path__[0]) / "include"
        libraries = sorted((rtc / "lib").glob("libnvrtc.so.*"))
        if libraries and (driver_include / "cuda.h").exists():
            return driver_include, rtc / "include", libraries[0]
    except ImportError:
        pass
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    library = cuda / "lib64/libnvrtc.so"
    if not library.exists():
        raise RuntimeError("找不到 NVRTC，请使用带 CUDA 的 PyTorch 环境或设置 CUDA_HOME")
    return cuda / "include", cuda / "include", library


@cache
def load_library() -> ctypes.CDLL:
    source = Path(__file__).with_name("cuda_kernels.cpp")
    driver_include, rtc_include, nvrtc = _cuda_paths()
    compiler = os.environ.get("CXX", "g++")
    flags = [
        "-std=c++17", "-O2", "-Wall", "-Wextra", "-fPIC", "-shared",
        f"-I{driver_include}", f"-I{rtc_include}", "-L/usr/lib/wsl/lib",
        "-l:libcuda.so.1", str(nvrtc), f"-Wl,-rpath,{nvrtc.parent}",
    ]
    key = hashlib.sha256(source.read_bytes() + repr((compiler, flags)).encode()).hexdigest()[:16]
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nanovllm"
    root.mkdir(parents=True, exist_ok=True)
    library = root / f"cuda_kernels_{key}.so"
    if not library.exists():
        # 不同推理进程可同时初始化，避免另一个进程加载未写完的文件。
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            output = Path(tmp) / library.name
            subprocess.run([compiler, str(source), *flags, "-o", str(output)], check=True)
            output.replace(library)
    return ctypes.CDLL(str(library))


def load_kernels(path: Path, capability: tuple[int, int], names: tuple[str, ...], defines: bytes = b""):
    """调用方按设备和编译参数缓存句柄，模块随 PyTorch 的 CUDA 上下文释放。"""
    char_p, void_p = ctypes.c_char_p, ctypes.c_void_p
    lib = load_library()
    lib.load_kernels.argtypes = [
        char_p, char_p, char_p, char_p, ctypes.c_int, ctypes.POINTER(char_p), ctypes.POINTER(void_p),
    ]
    lib.load_kernels.restype = char_p
    arch = f"--gpu-architecture=sm_{capability[0]}{capability[1]}".encode()
    include = f"--include-path={_cuda_paths()[0]}".encode()
    symbols = (char_p * len(names))(*(name.encode() for name in names))
    handles = (void_p * len(names))()
    error = lib.load_kernels(defines + path.read_bytes(), path.name.encode(), arch, include,
                             len(names), symbols, handles)
    if error is not None:
        raise RuntimeError(f"{path.name} 编译或加载失败\n" + error.decode(errors="replace"))
    return lib, tuple(handles)
