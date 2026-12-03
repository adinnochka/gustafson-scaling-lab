import ctypes
import hashlib
import json
import os
import socket
import time
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

STUDENT_ID = "230107064"


def get_machine_seed(worker_id: int) -> int:
    """Детерминированный сид с привязкой к машине, пользователю, ID студента и worker_id."""
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "student"
    node = os.uname().nodename if hasattr(os, "uname") else socket.gethostname()
    raw = f"{node}:{user}:{STUDENT_ID}:{worker_id}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:16], 16)


def _get_windows_rusage() -> dict:
    """Сбор счётчиков CPU и пикового RSS в Windows через стандартный ctypes (kernel32/psapi)."""
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.GetCurrentProcess()

    creation = ctypes.c_uint64()
    exit_t = ctypes.c_uint64()
    kernel_t = ctypes.c_uint64()
    user_t = ctypes.c_uint64()
    kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_t),
        ctypes.byref(kernel_t),
        ctypes.byref(user_t),
    )

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)

    utime_s = user_t.value / 1e7
    stime_s = kernel_t.value / 1e7
    maxrss_kb = pmc.PeakWorkingSetSize // 1024

    return {
        "self_utime_s": round(utime_s, 6),
        "self_stime_s": round(stime_s, 6),
        "self_maxrss_kb": maxrss_kb,
        "self_nvcsw": 0,
        "self_nivcsw": 0,
        "children_utime_s": 0.0,
        "children_stime_s": 0.0,
        "children_maxrss_kb": maxrss_kb,
        "children_nvcsw": 0,
        "children_nivcsw": 0,
    }


def get_rusage_snapshot() -> dict:
    """Снимок счётчиков CPU и памяти ОС."""
    if resource is None:
        return _get_windows_rusage()

    self_ru = resource.getrusage(resource.RUSAGE_SELF)
    child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "self_utime_s": round(self_ru.ru_utime, 6),
        "self_stime_s": round(self_ru.ru_stime, 6),
        "self_maxrss_kb": self_ru.ru_maxrss,
        "self_nvcsw": self_ru.ru_nvcsw,
        "self_nivcsw": self_ru.ru_nivcsw,
        "children_utime_s": round(child_ru.ru_utime, 6),
        "children_stime_s": round(child_ru.ru_stime, 6),
        "children_maxrss_kb": child_ru.ru_maxrss,
        "children_nvcsw": child_ru.ru_nvcsw,
        "children_nivcsw": child_ru.ru_nivcsw,
    }


def compute_gustafson_metrics(p: int, t1_wall_s: float, tp_wall_s: float, t_serial_s: float) -> dict:
    """Расчёт alpha_p, E_weak(p) и S_scaled(p) по закону Густафсона."""
    alpha_p = min(1.0, max(0.0, t_serial_s / tp_wall_s)) if tp_wall_s > 0 else 0.0
    e_weak = (t1_wall_s / tp_wall_s) if (t1_wall_s > 0 and tp_wall_s > 0) else 0.0
    s_scaled = p - alpha_p * (p - 1)
    return {
        "alpha_p": round(alpha_p, 6),
        "E_weak": round(e_weak, 6),
        "S_scaled": round(s_scaled, 6),
    }


def append_jsonl(filepath: str, record: dict) -> None:
    """Запись строки JSONL на диск с немедленным сбросом буфера."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())