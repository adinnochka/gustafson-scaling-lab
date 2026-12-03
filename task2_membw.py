import array
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_gustafson_metrics,
    get_machine_seed,
    get_rusage_snapshot,
)

LOG_PATH = "logs/task2.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2
PASSES = 40


def membw_worker(args: tuple) -> tuple:
    worker_id, m1_elements, passes = args
    seed = get_machine_seed(worker_id)

    buf = array.array(
        "Q",
        ((seed + i * 6364136223846793005) & 0xFFFFFFFFFFFFFFFF for i in range(m1_elements)),
    )
    mask = m1_elements - 1
    stride = 17
    acc = seed & 0xFFFFFFFFFFFFFFFF
    report_every = max(1, passes // 4)

    for p_idx in range(passes):
        idx = (worker_id * 104729 + p_idx * 13001) & mask
        for _ in range(m1_elements // 8):
            val = buf[idx]
            val = ((val ^ acc) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            buf[idx] = val
            acc ^= val
            idx = (idx + stride) & mask

        if worker_id == 0 and ((p_idx + 1) % report_every == 0):
            pct = int(((p_idx + 1) / passes) * 100)
            print(f"    -> прогресс прогона: {pct}%", flush=True)

    checksum = 0
    step = max(1, m1_elements // 1024)
    for i in range(0, m1_elements, step):
        checksum ^= buf[i]

    return os.getpid(), checksum, len(buf) * 8


def calibrate_m1() -> int:
    print("[Task 2] Калибровка M1 под целевое время T1 ~ 2.0s...", flush=True)
    probe_m = 1 << 18  # 256K QWORDs = 2 MiB
    t0 = time.perf_counter_ns()
    membw_worker((1, probe_m, 4))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9
    est_for_40_passes = elapsed_s * (PASSES / 4.0)
    scale = 2.0 / est_for_40_passes
    raw_m = max(1 << 16, int(probe_m * scale))
    power = round(raw_m.bit_length() - 1)
    m1 = 1 << power
    print(f"[Task 2] Калибровка завершена -> M1 = {m1} QWORDs ({(m1 * 8) / (1024**2):.2f} MiB)", flush=True)
    return m1


def run_trial(p: int, trial: int, m1: int, t1_baseline: float, run_idx: int, total_runs: int) -> float:
    print(f"[Task 2] Запуск [{run_idx}/{total_runs}] p={p}, trial={trial}...", flush=True)
    t_setup_start = time.perf_counter_ns()
    tasks = [(wid, m1, PASSES) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    results = list(executor.map(membw_worker, tasks))
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids = sorted({r[0] for r in results})
    combined_xor = 0
    total_bytes = 0
    for _, csum, nbytes in results:
        combined_xor ^= csum
        total_bytes += nbytes
    state_hash = hashlib.sha256(
        f"{STUDENT_ID}:{p}:{trial}:{combined_xor}:{total_bytes}".encode()
    ).hexdigest()
    executor.shutdown(wait=True)
    t_red_end = time.perf_counter_ns()

    t_setup_s = (t_setup_end - t_setup_start) / 1e9
    t_par_s = (t_par_end - t_par_start) / 1e9
    t_red_s = (t_red_end - t_red_start) / 1e9
    tp_s = t_setup_s + t_par_s + t_red_s

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    metrics = compute_gustafson_metrics(p, t1_baseline, tp_s, t_setup_s + t_red_s)
    record = {
        "task": "task2_membw",
        "student_id": STUDENT_ID,
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "M1_elements": m1,
        "total_footprint_mib": round(total_bytes / (1024 ** 2), 2),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup_s, 6),
        "T_parallel_s": round(t_par_s, 6),
        "T_reduce_s": round(t_red_s, 6),
        "Tp_s": round(tp_s, 6),
        **metrics,
        "state_sha256": state_hash,
        "rusage": get_rusage_snapshot(),
        "timestamp_ns": time.time_ns(),
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 2] Готово [{run_idx}/{total_runs}] p={p} trial={trial} | Footprint={record['total_footprint_mib']} MiB "
        f"| Tp={tp_s:.2f}s | E_weak={metrics['E_weak']:.4f} | S_scaled={metrics['S_scaled']:.4f}",
        flush=True,
    )
    return tp_s


def main():
    m1 = calibrate_m1()
    t1_times = []
    t1_baseline = None
    total_runs = len(WORKERS_LIST) * TRIALS_PER_P
    run_idx = 0

    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            run_idx += 1
            tp = run_trial(p, trial, m1, t1_baseline, run_idx, total_runs)
            if p == 1:
                t1_times.append(tp)
                t1_baseline = sum(t1_times) / len(t1_times)


if __name__ == "__main__":
    main()