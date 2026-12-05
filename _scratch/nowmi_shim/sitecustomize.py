"""临时垫片（只给开发自测用，不进项目正式代码）。

这台机器 2026-11-23 凌晨 WMI 服务卡死后，Python 的 platform.system() 会永久阻塞，
而 `import mujoco` 导入时就会调用它。把 platform 的 uname 结果预先缓存掉即可绕开。
用法：把本文件所在目录放进 PYTHONPATH（site 会在每个解释器启动时自动导入，
multiprocessing 的子进程也会生效）。
"""

import platform

platform._uname_cache = platform.uname_result(
    system="Windows", node="localhost", release="", version="", machine="AMD64"
)
