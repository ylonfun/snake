"""量一个 evolve 工作进程吃多少内存：导入各占多少、连续跑多少局会不会涨。"""

import ctypes
import ctypes.wintypes as wt
import sys
import time


class PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_kernel32 = ctypes.WinDLL("kernel32")
_kernel32.GetCurrentProcess.restype = wt.HANDLE
_kernel32.GetCurrentProcess.argtypes = []
_psapi = ctypes.WinDLL("psapi")
_psapi.GetProcessMemoryInfo.restype = wt.BOOL
_psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]


def mem_mb():
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    ok = _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    assert ok, ctypes.get_last_error()
    return (c.WorkingSetSize // 1048576, c.PagefileUsage // 1048576,
            c.PeakPagefileUsage // 1048576)


t0 = time.time()
print("start        ws / commit / peak-commit MB:", mem_mb())
import numpy

print("numpy        ", mem_mb())
import mujoco

print("mujoco       ", mem_mb())
import snake3d.evolve as ev

print("evolve       ", mem_mb(), f"{time.time() - t0:.1f}s")
import snake3d.coevolve as co

print("coevolve     ", mem_mb(), f"{time.time() - t0:.1f}s")
print("torch loaded:", "torch" in sys.modules)

from snake3d.config import CatMouseConfig, observation_dim, stage_overrides
from snake3d.env import CatMouseEnv

cfg = CatMouseConfig(**stage_overrides("full"), prey_type="mouse")
weights, bias = ev._instinct_genome(observation_dim(cfg))
env = CatMouseEnv(cfg)
print("env          ", mem_mb())
t1 = time.time()
for episode in range(400):
    obs, _ = env.reset(seed=episode)
    done = False
    while not done:
        action = ev._policy_action(weights, bias, obs, cfg)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    if episode % 100 == 99:
        print(f"after {episode + 1:4d} episodes", mem_mb(),
              f"{(time.time() - t1) / (episode + 1):.3f}s/局")
