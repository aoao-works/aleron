"""The wall behind the fence (guard.py): what the operating system itself refuses this process from now on.

Nothing takes it down again, not even native code that a program gets to run: `lock` cannot be undone.

  Windows  no new processes; no libraries from the network; no clipboard; four fifths of the memory of the machine
  Linux    no new processes (seccomp); files only where the fence lets a program go (Landlock, Linux 5.13 and later);
           no sockets to the outside if the program imports nothing that uses the network; four fifths of the memory

Where the system has no such thing, the fence is what there is. No `ctypes` here: its native part alone loads faster.
"""
from __future__ import annotations

import os
import sys


def lock(read, write, files, network: bool, temp: str = "") -> None:
    """read, write: folders. files: single files to read. network: may it open sockets? temp: where temporary files are."""
    try:
        if os.name == "nt":
            windows()
        elif sys.platform == "linux":
            linux(read, write, files, network, temp)
    except (ImportError, OSError, AttributeError, TypeError, ValueError, KeyError):
        if os.environ.get("ALERON_STRICT"):
            raise


def caller(handle: int, flags: int):
    """A function that calls what is in this library: call(name, argument, ...)."""
    import _ctypes

    class Word(_ctypes._SimpleCData):
        _type_ = "l"

    class Pointer(_ctypes._SimpleCData):
        _type_ = "P"

    class Function(_ctypes.CFuncPtr):
        _flags_, _restype_ = flags, Word

    class Library:
        _handle = handle

    def call(name, *args):
        return Function((name, Library))(*(Pointer(a) if a.__class__ is int else a for a in args))
    return call


def windows() -> None:
    import _ctypes
    call = caller(_ctypes.LoadLibrary("kernel32.dll", 0), _ctypes.FUNCFLAG_STDCALL)
    for policy, flags in ((13, 1), (6, 1), (10, 3)):        # child processes, extension points, where libraries come from
        call("SetProcessMitigationPolicy", policy, flags.to_bytes(4, "little"), 4)
    job = call("CreateJobObjectW", None, None)
    if job:
        limits = (0xFE).to_bytes(4, "little")               # the clipboard, the desktop, the settings of the system
        if call("SetInformationJobObject", job, 4, limits, 4):
            call("AssignProcessToJobObject", job, (1 << 64) - 1)
            size = bytes(bytearray(8))                      # (a new one: it is written into)
            if call("GetPhysicallyInstalledSystemMemory", size):    # a program that never stops filling a list must not stop the machine
                most = int.from_bytes(size, "little") * 1024 // 5 * 4
                call("SetInformationJobObject", job, 9, bytes(16) + b"\0\1" + bytes(94) + most.to_bytes(8, "little") + bytes(24), 144)


# ---------------------------------------------------------------- Linux
CALLS = {                                                   # the numbers of x86_64 and of arm64
    "x86_64": (0xC000003E, dict(execve=59, execveat=322, fork=57, vfork=58, ptrace=101, vm_read=310, vm_write=311, io_uring=425,
                                bpf=321, perf=298, keyctl=250, add_key=248, request_key=249, mount=165, unshare=272, setns=308,
                                userfaultfd=323, pidfd_getfd=438), 56, 41),
    "aarch64": (0xC00000B7, dict(execve=221, execveat=281, ptrace=117, vm_read=270, vm_write=271, io_uring=425, bpf=280, perf=241,
                                 keyctl=219, add_key=217, request_key=218, mount=40, unshare=97, setns=268, userfaultfd=282,
                                 pidfd_getfd=438), 220, 198),
}


def linux(read, write, files, network: bool, temp: str) -> None:
    import _ctypes
    from struct import pack
    call = caller(_ctypes.dlopen(None, 0), _ctypes.FUNCFLAG_CDECL)
    arch, refused, clone, socket = CALLS[os.uname().machine]
    if call("prctl", 38, 1, 0, 0, 0):                       # PR_SET_NO_NEW_PRIVS
        return
    landlock(call, pack, read, write, files, temp)
    most = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 5 * 4
    call("setrlimit", 2, pack("QQ", most, most))            # RLIMIT_DATA
    ALLOW, REFUSE = 0x7FFF0000, 0x00050000
    LOAD, EQUAL, LEAST, ANY, RETURN = 0x20, 0x15, 0x35, 0x45, 0x06
    ops = [(LOAD, 0, 0, 4), (EQUAL, 1, 0, arch), (RETURN, 0, 0, REFUSE | 1), (LOAD, 0, 0, 0),
           (LEAST, 0, 1, 0x40000000), (RETURN, 0, 0, REFUSE | 1)]               # the calls of another architecture
    for n in refused.values():
        ops += [(EQUAL, 0, 1, n), (RETURN, 0, 0, REFUSE | 1)]
    ops += [(EQUAL, 0, 1, 435), (RETURN, 0, 0, REFUSE | 38)]                    # clone3: threads are made by clone then
    ops += [(EQUAL, 0, 4, clone), (LOAD, 0, 0, 16), (ANY, 1, 0, 0x10000), (RETURN, 0, 0, REFUSE | 1), (RETURN, 0, 0, ALLOW)]
    families = (1, 2, 10, 16) if network else (1,)                              # AF_UNIX: pairs of sockets
    ops += [(EQUAL, 0, len(families) + 2, socket), (LOAD, 0, 0, 16)]
    ops += [(EQUAL, len(families) - k, 0, f) for k, f in enumerate(families)]
    ops += [(RETURN, 0, 0, REFUSE | 13), (RETURN, 0, 0, ALLOW)]
    code = b"".join(pack("HBBI", *op) for op in ops)
    at = id(code) + bytes.__basicsize__ - 1                 # where those bytes are
    call("prctl", 22, 2, pack("H6xQ", len(ops), at), 0, 0)  # PR_SET_SECCOMP


READ, CHANGE = 4 | 8, 2 | 16 | 32 | 128 | 256 | 512 | 1024 | 4096 | 8192 | 16384


def landlock(call, pack, read, write, files, temp: str) -> None:
    version = call("syscall", 444, None, 0, 1)
    if version < 1:
        return
    have = 0x1FFF if version < 2 else 0x3FFF if version < 3 else 0x7FFF
    rules = call("syscall", 444, pack("Q", have), 8, 0)
    if rules < 0:
        return

    def allow(path: str, access: int) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        if not os.path.isdir(path):
            access &= 1 | 2 | 4 | 16384
        call("syscall", 445, rules, 1, pack("=Qi", access & have, fd), 0)
        os.close(fd)
    for d in (*read, *files):
        allow(d, READ)
    for d in write:
        allow(d, READ | CHANGE)
    for d in ("/dev/null", "/dev/zero", "/dev/tty", "/dev/shm"):
        allow(d, READ | CHANGE)
    if temp:
        allow(temp, 16)                                     # to remove its own folder in the end
    call("syscall", 446, rules, 0)
    os.close(rules)
