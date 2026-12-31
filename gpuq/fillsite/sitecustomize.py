"""The part of --fill-mem that runs inside the job's own Python processes (see
gpuq/fillmem.py). Python loads this file at its start, because fill-mem puts
this folder first in PYTHONPATH. It waits for `import torch`; when CUDA starts,
it moves the memory of the job into PyTorch's pool. It never raises."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOCK = os.environ.get("GPUQ_FILL_SOCK")
_PID = os.getpid()      # another pid later: a forked child
_line = None    # the connection to the holder: its end tells that this process ends
_pool = None    # (MiB moved into PyTorch's pool, PyTorch's count of lost pools then)


def _connect():
    """At `import torch`, before CUDA opens its files: at the end of a process
    the kernel closes this connection first, and the holder is awake when the
    driver gives the memory back."""
    global _line
    import socket
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(5)
    s.connect("\0" + _SOCK)
    _line = s
    if os.getpid() == _PID:
        os.register_at_fork(after_in_child=_close)


def _close():
    global _line
    if _line:
        _line.close()
        _line = None


def _ask(text):
    _line.sendall(text.encode())
    return _line.recv(64).decode()


def _one_piece(torch):
    """The pool must be one piece of memory that grows in small steps
    (expandable_segments), or a large tensor finds no room in it.
    max_split_size_mb forbids to cut small tensors from a large piece. Set for
    this process only: the variables of the user stay as they are."""
    settings = (getattr(torch._C, "_accelerator_setAllocatorSettings", None)    # newer versions
                or torch.cuda.memory._set_allocator_settings)
    settings("expandable_segments:True,max_split_size_mb:100000000")


def _start():
    """Start CUDA (its context takes about half a GB and .2 s) in the memory
    that the holder frees for it. If another program takes that memory at the
    same moment, the holder has some more. False: somebody else has it all."""
    import ctypes
    cuda, dev, ctx = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_void_p()
    uuid = (ctypes.c_ubyte * 16)()
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(dev), 0)
            or cuda.cuDeviceGetUuid_v2(ctypes.byref(uuid), dev)):
        return False
    while True:
        answer = _ask(f"door {bytes(uuid).hex()}")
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
    global _pool
    try:
        import torch
        if _pool:
            return
        if _line is None:       # a child that was forked after `import torch`
            _connect()
        if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 1):
            raise RuntimeError("it needs PyTorch 2.1 or newer")
        if (os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING")
                or torch.cuda.memory.get_allocator_backend() != "native"):
            raise RuntimeError("PyTorch's own memory pool is switched off")
        if not _start():
            return _close()
        _one_piece(torch)
        blocks = _move(torch)
        mb = sum(b.numel() for b in blocks) >> 20
        del blocks
        torch.cuda.reset_peak_memory_stats()
        _keep(torch, mb)
        _pool = mb, _lost(torch)
        _line.sendall(f"got {mb}\n".encode())
        if os.getpid() != _PID and "multiprocessing.util" in sys.modules:
            # such a child ends without the functions of atexit
            sys.modules["multiprocessing.util"].Finalize(None, _end, exitpriority=-1000)
    except Exception as e:  # noqa: BLE001 - the job goes on as without fill-mem
        why = "no free GPU memory" if "out of memory" in repr(e) else repr(e)
        os.write(2, f"[fill-mem] off in process {os.getpid()}: {why}\n".encode())
        _quiet(lambda: _line.sendall(b"off\n"))
        _quiet(_close)


def _lost(torch):
    """How often PyTorch gave its free memory back to the GPU because an
    allocation failed."""
    return torch._C._cuda_memoryStats(0).get("num_alloc_retries", 0)


def _end():
    """The last thing before the process ends: give the memory back in steps."""
    if _line and _pool:
        torch = sys.modules["torch"]
        _line.sendall(f"peak {torch.cuda.max_memory_allocated() >> 20} "
                      f"{_lost(torch) - _pool[1]}\nbye\n".encode())
        _close()
        torch._C._gpuq_empty_cache()


def _keep(torch, mb):
    """Keep the pool, and show its free part as free memory to the script."""
    def pool_free():
        return torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    def empty_cache(*a, **k):
        """Instead of giving memory back to the GPU: take again what PyTorch
        gave back by itself after an out-of-memory error."""
        before, more = torch._C._cuda_memoryStats(0), []
        try:
            while torch.cuda.memory_reserved() >> 20 < mb - 20 and real_info()[0] > 600 << 20:
                more.append(torch.empty(240 << 20, dtype=torch.uint8, device="cuda"))
        except torch.cuda.OutOfMemoryError:     # somebody was faster, or the script set a limit
            pass
        if more:        # these were no tensors of the script: its peaks are still those before
            more.clear()
            torch._C._cuda_resetPeakMemoryStats(0)
            kept.update(before)

    def higher(new, old):
        for key, was in old.items():
            if isinstance(was, dict):
                higher(new.get(key, {}), was)
            elif key == "peak":
                new[key] = max(new.get(key, 0), was)
        return new

    def with_peaks(real):
        return lambda dev=0: higher(real(dev), {} if dev else kept)

    def and_forget(real):
        def reset_peak(dev=0):
            if not dev:
                kept.clear()
            return real(dev)
        return reset_peak

    def with_pool(real):
        def mem_get_info(*a, **k):
            free, total = real(*a, **k)
            return free + pool_free(), total
        return mem_get_info
    kept = {}       # PyTorch's statistics from before the pool was taken again
    real_info = torch.cuda.memory.mem_get_info
    torch._C._gpuq_empty_cache = torch._C._cuda_emptyCache
    for change, *names in ((lambda real: empty_cache, "_cuda_emptyCache", "_accelerator_emptyCache"),
                           (with_peaks, "_cuda_memoryStats", "_accelerator_getDeviceStats"),
                           (and_forget, "_cuda_resetPeakMemoryStats", "_accelerator_resetPeakStats")):
        for name in names:
            if hasattr(torch._C, name):
                setattr(torch._C, name, change(getattr(torch._C, name)))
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
    import atexit
    import importlib.abc
    import importlib.util
    atexit.register(_quiet, _end)       # registered first, so it runs last

    class Torch(importlib.abc.MetaPathFinder):
        """Stays until torch is loaded: other packages only ask whether torch
        exists (importlib.util.find_spec), before anybody imports it."""
        busy = False

        def find_spec(self, name, path, target=None):
            if name != "torch" or self.busy or name in sys.modules:
                return None
            self.busy = True
            try:
                spec = importlib.util.find_spec(name)
            finally:
                self.busy = False
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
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


if _SOCK:
    _quiet(_hook)
_next()
