"""The part of --fill-mem that runs inside the job's own Python processes (see
gpuq/fillmem.py). Python loads this file at its start, because fill-mem puts
this folder first in PYTHONPATH. It waits for `import torch`; when CUDA starts,
it moves the memory of the job into PyTorch's pool. It never raises."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOCK = os.environ.get("GPUQ_FILL_SOCK")


_line = None    # the connection to the holder: its end tells that this process ends


def _connect():
    """At `import torch`, before CUDA opens its files: at the end of a process
    the kernel closes this connection first, and the holder is awake when the
    driver gives the memory back."""
    global _line
    import socket
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(5)
    s.connect(_SOCK)
    _line = s
    os.register_at_fork(after_in_child=_close)


def _close():
    global _line
    if _line:
        _line.close()
        _line = None


def _ask(text):
    _line.sendall(text.encode())
    return _line.recv(64).decode()


def _settings():
    """The pool must be one piece of memory that grows in small steps
    (expandable_segments), or a large tensor finds no room in it.
    max_split_size_mb forbids to cut small tensors from a large piece."""
    import re
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        old = os.environ.get(name)
        if old or name == "PYTORCH_CUDA_ALLOC_CONF" and "PYTORCH_ALLOC_CONF" not in os.environ:
            os.environ[name] = ",".join([x for x in (old or "").split(",") if x and not re.match(
                r"\s*(expandable_segments|max_split_size_mb)\s*:", x)] + ["expandable_segments:True"])


def _start():
    """Start CUDA (its context takes about half a GB and .2 s) in the memory
    that the holder frees for it. If another program takes that memory at the
    same moment, the holder has some more. False: somebody else has it all."""
    import ctypes
    cuda, dev, ctx = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_void_p()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(dev), 0):
        return False
    while True:
        answer = _ask("door")
        if answer != "open":
            return False
        if not cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev):
            return True


def _move(torch):
    """Take the memory from the holder, one small piece after the other."""
    free, blocks = 0, []
    while True:
        answer = _ask("next")
        if not answer.isdigit():
            return blocks
        free += int(answer)
        size = free // 20 * 20
        while size >= 20:
            try:
                blocks.append(torch.empty(size << 20, dtype=torch.uint8, device="cuda"))
                free -= size
                size = min(size, free // 20 * 20)
            except torch.cuda.OutOfMemoryError:     # somebody was faster
                size = size // 40 * 20
                free = size


def _take():
    """At the start of CUDA in this process, before its first tensor."""
    try:
        import atexit
        import torch
        if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 1):
            raise RuntimeError("it needs PyTorch 2.1 or newer")
        _settings()
        if not _start():
            return _close()
        blocks = _move(torch)
        mb = sum(b.numel() for b in blocks) >> 20
        del blocks
        torch.cuda.reset_peak_memory_stats()
        _keep(torch, mb)
        _line.sendall(f"got {mb}\n".encode())

        def end():
            """Give the memory back in steps before the process ends."""
            _line.sendall(f"peak {torch.cuda.max_memory_allocated() >> 20}\n".encode())
            _close()
            torch._C._gpuq_empty_cache()
        atexit.register(_quiet, end)
    except Exception as e:  # noqa: BLE001 - the job goes on as without fill-mem
        os.write(2, f"[fill-mem] off in process {os.getpid()}: {e!r}\n".encode())
        _quiet(_close)


def _keep(torch, mb):
    """Keep the pool, and show its free part as free memory to the script."""
    def pool_free():
        return torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    def empty_cache(*a, **k):
        """Instead of giving memory back to the GPU: take again what PyTorch
        gave back by itself after an out-of-memory error."""
        more = []
        while torch.cuda.memory_reserved() >> 20 < mb - 20 and real_info()[0] > 600 << 20:
            more.append(torch.empty(240 << 20, dtype=torch.uint8, device="cuda"))

    def with_pool(real):
        def mem_get_info(*a, **k):
            free, total = real(*a, **k)
            return free + pool_free(), total
        return mem_get_info
    real_info = torch.cuda.memory.mem_get_info
    torch._C._gpuq_empty_cache = torch._C._cuda_emptyCache
    for name in ("_cuda_emptyCache", "_accelerator_emptyCache"):
        if hasattr(torch._C, name):
            setattr(torch._C, name, empty_cache)
    torch.cuda.memory.mem_get_info = torch.cuda.mem_get_info = with_pool(real_info)
    acc = getattr(torch, "accelerator", None)
    if hasattr(acc, "get_memory_info"):
        acc.get_memory_info = with_pool(acc.get_memory_info)


def _quiet(f, *a):
    try:
        f(*a)
    except Exception:  # noqa: BLE001
        pass


def _hook():
    import importlib.abc
    import importlib.util

    class Torch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "torch":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec("torch")
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                _quiet(_settings)
                _quiet(_connect)
                run(module)
                if _line:
                    _quiet(lambda: module.cuda._lazy_call(_take))
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Torch())


def _next():
    """Load the sitecustomize that this file stands in front of, if there is one."""
    import importlib.machinery
    import importlib.util
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", sys.path)
    if spec and spec.loader:
        module = importlib.util.module_from_spec(spec)
        sys.modules["sitecustomize"] = module
        spec.loader.exec_module(module)


if _SOCK and os.path.exists(_SOCK):
    _quiet(_hook)
_next()
