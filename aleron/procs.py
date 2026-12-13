"""`multiprocessing` and ProcessPoolExecutor by threads: no program may start processes (guard.py).

What a process would get as a copy, its arguments and what comes through a queue, a thread gets as a copy too."""
import concurrent.futures
import concurrent.futures.thread
import copy
import itertools
import os
import queue
import threading
from array import array


def own(x):
    try:
        return copy.deepcopy(x)
    except Exception:                        # a lock, an open file: what processes share too, or could not get at all
        return x


class Shared:
    def __deepcopy__(self, memo):
        return self


class Process(threading.Thread):
    count = itertools.count(1)
    started: list = []
    code = None

    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):
        super().__init__(None, target, name or f"Process-{next(Process.count)}", tuple(map(own, args)),
                         {k: own(v) for k, v in (kwargs or {}).items()}, daemon=True)
        self.alone = bool(daemon)            # (nobody waits for it in the end)
        self.over = False

    def start(self):
        run = self.run

        def go():
            try:
                run()
                self.code = 0
            except SystemExit as ex:
                self.code = ex.code if isinstance(ex.code, int) else 0 if ex.code is None else 1
            except BaseException:
                self.code = 1
                raise
        self.run = go
        if not Process.started:
            import atexit
            atexit.register(lambda: [p.join() for p in Process.started if not p.alone])
        Process.started.append(self)
        super().start()

    def join(self, timeout=None):
        if not self.over:
            super().join(timeout)

    def is_alive(self):
        return not self.over and super().is_alive()

    def terminate(self):                     # (a thread cannot be stopped: nobody waits for it any more)
        self.over, self.code = True, -15 if self.code is None else self.code
    kill = terminate

    def close(self):
        pass

    @property
    def exitcode(self):
        return self.code

    @property
    def pid(self):
        return os.getpid() if self.ident else None

    @property
    def daemon(self):
        return self.__dict__.get("alone", True)

    @daemon.setter
    def daemon(self, x):
        self.alone = bool(x)


class Queue(Shared, queue.Queue):
    def put(self, obj, block=True, timeout=None):
        super().put(own(obj), block, timeout)

    def close(self):
        pass
    join_thread = cancel_join_thread = close


class Value(Shared):
    def __init__(self, code="i", value=None, *args, lock=True):
        self.value = (0.0 if code in ("d", "f") else 0) if value is None else value
        self.lock = threading.RLock()

    def get_lock(self):
        return self.lock

    def get_obj(self):
        return self


class Array(Shared, array):
    def __new__(cls, code, init, *, lock=True):
        out = super().__new__(cls, code, [0] * init if isinstance(init, int) else init)
        out.lock = threading.RLock()
        return out

    def __init__(self, *args, **kw):
        pass

    def __getitem__(self, k):
        x = super().__getitem__(k)
        return list(x) if isinstance(k, slice) else x

    get_lock, get_obj = Value.get_lock, Value.get_obj


class Dict(Shared, dict):
    pass


class List(Shared, list):
    pass


class Namespace(Shared):
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Manager(Shared):
    dict, list, Namespace, Value, Array = Dict, List, Namespace, Value, Array
    Queue = JoinableQueue = Queue
    Lock, RLock, Event, Condition = map(staticmethod, (threading.Lock, threading.RLock, threading.Event, threading.Condition))
    Semaphore, BoundedSemaphore, Barrier = map(staticmethod, (threading.Semaphore, threading.BoundedSemaphore, threading.Barrier))

    def start(self, *args):
        pass
    shutdown = start

    def __enter__(self):
        return self

    def __exit__(self, *ex):
        pass


class ProcessPoolExecutor(concurrent.futures.thread.ThreadPoolExecutor):
    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=(), *, max_tasks_per_child=None):
        super().__init__(max_workers or os.cpu_count(), "", initializer, own(initargs))

    def submit(self, fn, /, *args, **kw):
        return super().submit(fn, *map(own, args), **{k: own(v) for k, v in kw.items()})


class This:
    """The process."""
    name, daemon, exitcode, pid = "MainProcess", False, None, os.getpid()
    ident = pid

    def __init__(self, name="MainProcess"):
        self.name = name


def current_process():
    t = threading.current_thread()
    return t if isinstance(t, Process) else This() if t is threading.main_thread() else This(t.name)


def install() -> None:
    import multiprocessing as mp
    import multiprocessing.pool as pools
    from multiprocessing.dummy import Pipe

    class Pool(pools.ThreadPool):
        def __init__(self, processes=None, initializer=None, initargs=(), maxtasksperchild=None, context=None):
            super().__init__(processes, initializer, own(initargs))

        def apply_async(self, func, args=(), kwds={}, callback=None, error_callback=None):
            return super().apply_async(func, own(tuple(args)), own(dict(kwds)), callback, error_callback)

        def _map_async(self, func, iterable, *args, **kw):
            return super()._map_async(func, [own(x) for x in iterable], *args, **kw)

        def imap(self, func, iterable, chunksize=1):
            return super().imap(func, (own(x) for x in iterable), chunksize)

        def imap_unordered(self, func, iterable, chunksize=1):
            return super().imap_unordered(func, (own(x) for x in iterable), chunksize)

    concurrent.futures.ProcessPoolExecutor = ProcessPoolExecutor
    vars(mp).update(
        Pool=Pool, Process=Process, Queue=Queue, JoinableQueue=Queue, SimpleQueue=Queue, Manager=Manager, Pipe=Pipe, Value=Value, Array=Array,
        RawValue=Value, RawArray=Array, current_process=current_process, parent_process=lambda: None,
        active_children=lambda: [p for p in Process.started if p.is_alive()], get_context=lambda method=None: mp,
        set_start_method=lambda method, force=False: None, get_start_method=lambda allow_none=False: "spawn", freeze_support=lambda: None,
        Lock=threading.Lock, RLock=threading.RLock, Event=threading.Event, Condition=threading.Condition, Semaphore=threading.Semaphore,
        BoundedSemaphore=threading.BoundedSemaphore, Barrier=threading.Barrier)


def loaders() -> None:
    """DataLoader(num_workers=4) of PyTorch: without processes."""
    from torch.utils.data import DataLoader
    init = DataLoader.__init__

    def __init__(self, dataset, *args, **kw):
        if len(args) > 4:                    # (batch_size, shuffle, sampler, batch_sampler, num_workers)
            args = (*args[:4], 0, *args[5:])
        for k in ("num_workers", "prefetch_factor", "persistent_workers", "multiprocessing_context", "worker_init_fn", "timeout"):
            kw.pop(k, None)
        init(self, dataset, *args, **kw)
    DataLoader.__init__ = __init__
