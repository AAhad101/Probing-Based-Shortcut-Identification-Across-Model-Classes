"""Check that this job can really use its GPU, and say why not if it can't.

    .venv/bin/python slurm/gpu_check.py        # exit 0 = CUDA works, 3 = it does not

Called by slurm/env.sh:gpu_diagnostics at the start of GPU jobs. Asks the CUDA driver directly
(libcuda cuInit, before torch is imported) so the real driver error code is printed, then
initialises torch's CUDA and runs a small matmul.
"""

import ctypes
import os
import sys


def driver_check() -> bool:
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        print(f"libcuda.so.1: cannot load ({e}) -> driver library missing / not visible")
        return False
    name = ctypes.c_char_p()
    rc = cuda.cuInit(0)
    cuda.cuGetErrorName(rc, ctypes.byref(name))
    print(f"cuInit(0) = {rc} ({name.value.decode() if name.value else '?'})")
    if rc != 0:
        hints = {100: "no device visible to this process (CUDA_VISIBLE_DEVICES / cgroup)",
                 2: "out of memory during init (address-space limit? see ulimit -v above)",
                 304: "an OS call failed (often /dev/nvidia-uvm blocked or missing)",
                 999: "unknown error (driver/GPU state on this node, or device files blocked)"}
        print(f"  -> {hints.get(rc, 'see the CUDA driver API error list')}")
        return False
    n = ctypes.c_int()
    cuda.cuDeviceGetCount(ctypes.byref(n))
    ver = ctypes.c_int()
    cuda.cuDriverGetVersion(ctypes.byref(ver))
    print(f"driver API: {n.value} device(s), CUDA driver version {ver.value // 1000}.{ver.value % 1000 // 10}")
    for i in range(n.value):
        dev, bus = ctypes.c_int(), ctypes.create_string_buffer(32)
        cuda.cuDeviceGet(ctypes.byref(dev), i)
        cuda.cuDeviceGetPCIBusId(bus, 32, dev)
        print(f"  CUDA device {i} = PCI {bus.value.decode()}")
    return n.value > 0


def torch_check() -> bool:
    import torch
    print(f"torch {torch.__version__} built for CUDA {torch.version.cuda}")
    try:
        torch.cuda.init()
    except Exception as e:  # the real reason, which is_available() hides behind a warning
        print(f"torch.cuda.init() failed: {type(e).__name__}: {e}")
        return False
    print(f"torch sees {torch.cuda.device_count()} device(s): "
          + ", ".join(f"{torch.cuda.get_device_name(i)} {torch.cuda.get_device_capability(i)}"
                      for i in range(torch.cuda.device_count())))
    x = torch.randn(1024, 1024, device="cuda")
    y = (x @ x).sum().item()
    torch.cuda.synchronize()
    print(f"matmul on cuda ok ({y:.1f})")
    return True


def device_access() -> None:
    """Which /dev/nvidia* files this job may open (Slurm's device cgroup decides)."""
    import glob
    res = []
    for path in sorted(glob.glob("/dev/nvidia*")):
        if os.path.isdir(path):
            continue
        try:
            os.close(os.open(path, os.O_RDWR))
            res.append(f"{os.path.basename(path)}=ok")
        except OSError as e:
            res.append(f"{os.path.basename(path)}=DENIED({e.errno})")
    print("open() test:", " ".join(res) or "(no /dev/nvidia* files)")
    if any(r.startswith("nvidia-uvm=DENIED(5)") for r in res):
        print("  -> nvidia-uvm gives an I/O error (errno 5): the UVM driver is broken on this node, usually"
              " because one of its GPUs has crashed (see 'Unable to determine the device handle' above)."
              " CUDA then fails for every GPU on the node: exclude it.")
    elif any("uvm=DENIED(1)" in r or "uvm=DENIED(13)" in r for r in res):
        print("  -> nvidia-uvm blocked by permissions / the job's device cgroup: a Slurm configuration issue.")


def main() -> int:
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')} "
          f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS', 'unset')}")
    device_access()
    ok = driver_check()
    ok = torch_check() and ok
    print("GPU CHECK:", "OK" if ok else "FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
