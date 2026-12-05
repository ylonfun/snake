import time, sys
t = time.perf_counter(); import platform; s = platform.system(); print("platform.system ->", repr(s), f"{time.perf_counter()-t:.2f}s", flush=True)
t = time.perf_counter(); import mujoco; print("import mujoco ok", mujoco.__version__, f"{time.perf_counter()-t:.2f}s", flush=True)
t = time.perf_counter(); import snake3d.config; print("snake3d.config ok", f"{time.perf_counter()-t:.2f}s", flush=True)
