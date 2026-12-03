import hashlib
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_gustafson_metrics,
    get_machine_seed,
    get_rusage_snapshot,
)

LOG_PATH = "logs/task1.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3


def mc_worker(args: tuple) -> tuple:
    worker_id, n_samples, steps = args
    seed = get_machine_seed(worker_id)
    rng = random.Random(seed)

    acc = 0.0
    dt = 1.0 / steps
    sqrt_dt = math.sqrt(dt)
    report_every = max(1, n_samples // 4)

    for i in range(1, n_samples + 1):
        h2, f, idx = 0.0, 0.5, i + (seed & 0xFFFF)
        while idx > 0:
            h2 += f * (idx & 1)
            idx >>= 1
            f *= 0.5

        x = h2 - 0.5
        path_energy = 0.0
        for _ in range(steps):
            u1 = max(1e-12, rng.random())
            u2 = rng.random()
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            v_x = 0.5 * x * x + 0.25 * (x ** 4)
            path_energy += math.exp(-v_x * dt)
            x += -0.1 * x * dt + sqrt_dt * z
        acc += path_energy / steps

        if worker_id == 0 and (i % report_every == 0):
            pct = int((i / n_samples) * 100)
            print(f"    -> прогресс прогона: {pct}%", flush=True)

    return os.getpid(), acc, n_samples


def calibrate_n1(steps: int = 40) -> int:
    print("[Task 1] Калибровка N1 под целевое время T1 ~ 2.0s...", flush=True)
    probe_n = 10_000
    t0 = time.perf_counter_ns()
    mc_worker((1, probe_n, steps))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9
    rate = probe_n / elapsed_s
    n1 = max(100, int(rate * 2.0))
    print(f"[Task 1] Калибровка завершена за {elapsed_s:.2f}s -> N1 = {n1}", flush=True)
    return n1


def run_trial(p: int, trial: int, n1: int, steps: int, t1_baseline: float, run_idx: int, total_runs: int) -> float:
    print(f"[Task 1] Запуск [{run_idx}/{total_runs}] p={p}, trial={trial}...", flush=True)
    t_setup_start = time.perf_counter_ns()
    tasks = [(wid, n1, steps) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    list(executor.map(mc_worker, [(wid + 1, 10, 2) for wid in range(p)]))
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    results = list(executor.map(mc_worker, tasks))
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids = sorted({r[0] for r in results})
    total_integral = sum(r[1] for r in results) / (p * n1)
    state_hash = hashlib.sha256(
        f"{STUDENT_ID}:{p}:{trial}:{total_integral:.15f}".encode()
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
        "task": "task1_mc",
        "student_id": STUDENT_ID,
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "N1": n1,
        "N_total": p * n1,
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
        f"[Task 1] Готово [{run_idx}/{total_runs}] p={p} trial={trial} | Tp={tp_s:.2f}s "
        f"| E_weak={metrics['E_weak']:.4f} | S_scaled={metrics['S_scaled']:.4f}",
        flush=True,
    )
    return tp_s


def main():
    steps = 40
    n1 = calibrate_n1(steps=steps)
    t1_times = []
    t1_baseline = None
    total_runs = len(WORKERS_LIST) * TRIALS_PER_P
    run_idx = 0

    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            run_idx += 1
            tp = run_trial(p, trial, n1, steps, t1_baseline, run_idx, total_runs)
            if p == 1:
                t1_times.append(tp)
                t1_baseline = sum(t1_times) / len(t1_times)


if __name__ == "__main__":
    main()