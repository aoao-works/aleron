"""Run a script, then print the process's peak working set (Windows) as `PEAK_MB n`."""
import ctypes
import ctypes.wintypes as w
import runpy
import sys


class Counters(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak", ctypes.c_size_t)] + \
               [(n, ctypes.c_size_t) for n in ("ws", "qpp", "qp", "qnpp", "qnp", "pf", "ppf")]


sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
c = Counters()
c.cb = ctypes.sizeof(Counters)
k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
k32.GetCurrentProcess.restype = w.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
assert psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
print("PEAK_MB", c.peak >> 20)
