"""DiT-only ONNX Runtime C API for the Ryzen AI Software 1.8 worker.

Use one ORT environment for both the long-lived attention graph and the
int4 sessions. ctypes releases the GIL during CreateSession/ReleaseSession.
Only those calls run in parallel. Register all custom ops on the main thread.
"""
import ctypes as C
import os
import time
import weakref

import numpy as np

from common import DIT_LAYERS, PROJECTIONS
from npu_config import Npu, PROVIDER

Handle = C.c_void_p
String = C.c_char_p
PathString = C.c_wchar_p
Size = C.c_size_t
Int = C.c_int


def strings(names):
    return (String * len(names))(*(name.encode() for name in names))


class OrtApi:
    def __init__(self, directory):
        self.dll = C.WinDLL(str(directory / "onnxruntime.dll"))
        self.dll.OrtGetApiBase.restype = C.POINTER(Handle)
        base = self.dll.OrtGetApiBase()
        version = C.WINFUNCTYPE(String)(base[1])()
        if version != b"1.27.0" or C.sizeof(Handle) != 8:
            raise RuntimeError(f"-ParallelLoad requires 64-bit ORT 1.27.0, found {version!r}")
        table = C.WINFUNCTYPE(C.POINTER(Handle), C.c_uint32)(base[0])(27)
        if not table:
            raise RuntimeError("ORT API 27 unavailable")

        # Slot numbers in the SDK's onnxruntime_c_api.h, checked against
        # OrtApi for this exact DLL version before using the function table.
        def bind(slot, result, *args):
            return C.WINFUNCTYPE(result, *args)(table[slot])

        message = bind(2, String, Handle)
        release = bind(93, None, Handle)

        def check(status, func, args):
            if status:
                try:
                    raise RuntimeError(message(status).decode("utf-8", "replace"))
                finally:
                    release(status)

        def checked(slot, *args):
            fn = bind(slot, Handle, *args)
            fn.errcheck = check
            return fn

        self.create_env = checked(3, Int, String, Handle)
        self.release_env = bind(92, None, Handle)
        self.register_ep = checked(301, Handle, String, PathString)
        self.devices = checked(303, Handle, Handle, Handle)
        self.ep_name = bind(312, String, Handle)
        self.device = bind(316, Handle, Handle)
        self.device_type = bind(307, Int, Handle)
        self.create_memory = checked(69, Int, Int, Handle)
        self.release_memory = bind(94, None, Handle)
        self.options = checked(10, Handle)
        self.release_options = bind(100, None, Handle)
        self.set_optimization = checked(23, Handle, Int)
        self.set_threads = checked(24, Handle, Int)
        self.set_inter = checked(25, Handle, Int)
        self.set_config = checked(130, Handle, String, String)
        self.disable_arena = checked(19, Handle)
        self.disable_pattern = checked(17, Handle)
        self.add_provider = checked(304, Handle, Handle, Handle, Size, Handle, Handle, Size)
        self.add_ops = checked(228, Handle, PathString)
        self.create = checked(7, Handle, PathString, Handle, Handle)
        self.release_session = bind(95, None, Handle)
        self.tensor = checked(49, Handle, Handle, Size, Handle, Size, Int, Handle)
        self.release_tensor = bind(96, None, Handle)
        self.run = checked(9, Handle, Handle, Handle, Handle, Size, Handle, Size, Handle)


class ParallelNpu(Npu):
    # Simultaneous CreateSession calls sometimes made subsequent tiles
    # as slow as the first. Keep all four loads concurrent but offset
    # their starts slightly. This is a scheduling hint, not a barrier.
    projection_start_gap_s = 0.003

    def _register(self):
        api = self.api = OrtApi(self.deployment)
        self.env, self.memory = Handle(), Handle()
        api.create_env(3, b"h3", C.byref(self.env))
        weakref.finalize(self, api.release_env, self.env)
        api.create_memory(1, 0, C.byref(self.memory))
        weakref.finalize(self, api.release_memory, self.memory)
        previous = os.getcwd()
        try:
            os.chdir(self.deployment)
            api.register_ep(self.env, PROVIDER.encode(), str(self.dll))
        finally:
            os.chdir(previous)
        devices, count = C.POINTER(Handle)(), Size()
        api.devices(self.env, C.byref(devices), C.byref(count))
        npu = [d for d in devices[:count.value]
               if api.ep_name(d) == PROVIDER.encode() and api.device_type(api.device(d)) == 2]
        if not npu:
            raise RuntimeError("The Ryzen AI Light EP did not find an NPU")
        self.devices = (Handle * len(npu))(*npu)
        self.prepared = {}

    def options(self, path, projection):
        api, opt = self.api, Handle()
        api.options(C.byref(opt))
        weakref.finalize(self, api.release_options, opt)
        api.set_threads(opt, self.threads)
        api.set_inter(opt, 1)
        api.set_optimization(opt, int(projection))
        for pool in (b"intra", b"inter"):
            api.set_config(opt, b"session." + pool + b"_op.allow_spinning", b"0")
        if projection:
            api.disable_arena(opt)
            api.disable_pattern(opt)
            api.add_provider(opt, self.env, self.devices, len(self.devices), None, None, 0)
            for key, value in self.projection_options(path).items():
                api.set_config(opt, key.encode(), value.encode())
        else:
            ep = {"dd_cache": str(path.parent / "cache"), "compile_fusion_rt": "0",
                  "onnx_custom_ops_const_key": ""}
            api.add_provider(opt, self.env, self.devices, len(self.devices),
                             strings(ep), strings(ep.values()), len(ep))
        api.add_ops(opt, str(self.dll))
        return opt

    def prepare(self, parts):
        for index in range(DIT_LAYERS):
            for order, name in enumerate(PROJECTIONS):
                path = parts.dit_matrix(index, name) / "replaced.onnx"
                if path.with_name("source_refs.json").exists():
                    raise ValueError("Use the packaged projection files or omit -ParallelLoad")
                local = self.model_path(path)
                self.prepared[path] = local, self.options(local, True), order * self.projection_start_gap_s

    def session(self, path, kind):
        if kind == "dit":
            path, options, delay = self.prepared[path]
            if delay:
                time.sleep(delay)
        elif kind == "attention":
            path = self.model_path(path)
            options = self.options(path, False)
        else:
            raise ValueError(f"Unexpected parallel DiT session type {kind}")
        return Session(self, path, options)


class Session:
    def __init__(self, npu, path, options):
        self.npu = npu
        self.handle = Handle()
        npu.api.create(npu.env, str(path), options, C.byref(self.handle))
        weakref.finalize(self, npu.api.release_session, self.handle)

    def run_into(self, feeds, outputs):
        # OrtValues borrow the NumPy buffers through this synchronous call.
        api, values = self.npu.api, []
        try:
            for a in (*feeds.values(), *outputs.values()):
                if not a.flags.c_contiguous or a.dtype not in (np.float32, np.uint16):
                    raise ValueError("Expected contiguous fp32 or raw bf16 buffers")
                value = Handle()
                shape = (C.c_int64 * a.ndim)(*a.shape)
                api.tensor(self.npu.memory, a.ctypes.data, a.nbytes, shape, a.ndim,
                           1 if a.dtype == np.float32 else 16, C.byref(value))
                values.append(value)
            n, m = len(feeds), len(outputs)
            api.run(self.handle, None, strings(feeds), (Handle * n)(*values[:n]), n,
                    strings(outputs), m, (Handle * m)(*values[n:]))
        finally:
            for value in values:
                api.release_tensor(value)

    def run(self, output_names, feeds):
        output = np.empty_like(feeds["q"])
        self.run_into(feeds, {"Y": output})
        return [output]
