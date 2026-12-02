"""Compile native/force_gpu.cu to native/force_gpu.ptx with NVRTC (compute capability 12.0, no fused multiply-add).

Set NVRTC_DIR to the directory that holds nvrtc64_130_0.dll and nvrtc-builtins64_130.dll.
"""
import ctypes as c
import os
from pathlib import Path

P = Path(__file__).resolve().parent / "native"
libdir = Path(os.environ["NVRTC_DIR"])
os.environ["PATH"] = str(libdir) + os.pathsep + os.environ.get("PATH", "")
handle = os.add_dll_directory(str(libdir))
builtins = c.CDLL(str(libdir / "nvrtc-builtins64_130.dll"), winmode=0)
dll = c.CDLL(str(libdir / "nvrtc64_130_0.dll"), winmode=0)


def bind(name, args):
    f = getattr(dll, name)
    f.argtypes = args
    f.restype = c.c_int
    return f


create = bind("nvrtcCreateProgram", [c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p, c.c_int, c.c_void_p, c.c_void_p])
compile_ = bind("nvrtcCompileProgram", [c.c_void_p, c.c_int, c.POINTER(c.c_char_p)])
size = bind("nvrtcGetPTXSize", [c.c_void_p, c.POINTER(c.c_size_t)])
get = bind("nvrtcGetPTX", [c.c_void_p, c.c_void_p])
logsize = bind("nvrtcGetProgramLogSize", [c.c_void_p, c.POINTER(c.c_size_t)])
logget = bind("nvrtcGetProgramLog", [c.c_void_p, c.c_void_p])
destroy = bind("nvrtcDestroyProgram", [c.POINTER(c.c_void_p)])
prog = c.c_void_p()
assert create(c.byref(prog), (P / "force_gpu.cu").read_bytes(), b"force_gpu.cu", 0, None, None) == 0
options = (c.c_char_p * 3)(b"--gpu-architecture=compute_120", b"--fmad=false", b"--std=c++11")
rc = compile_(prog, 3, options)
n = c.c_size_t()
logsize(prog, c.byref(n))
buf = c.create_string_buffer(n.value)
logget(prog, buf)
print(buf.value.decode(), flush=True)
assert rc == 0, rc
assert size(prog, c.byref(n)) == 0
buf = c.create_string_buffer(n.value)
assert get(prog, buf) == 0
(P / "force_gpu.ptx").write_bytes(buf.raw)
destroy(c.byref(prog))
print("PTX bytes", n.value)
