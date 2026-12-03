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

LOG_PATH = "logs/task3.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2


def extract_worker(args: tuple) -> tuple:
    worker_id, k1 = args
    seed = get_machine_seed(worker_id)
    candidates = []
    prefix = f"{seed}:".encode("utf-8")
    report_every = max(1, k1 // 4)

    for i in range(k1):
        h = hashlib.sha256(prefix + i.to_bytes(8, "little")).digest()
        h = hashlib.sha256(h).digest()
        tag = int.from_bytes(h[:8], "big")
        if (tag & 0x3) == 0:
            bucket = tag >> 44
            candidates.append((bucket, tag, worker_id, i))

        if worker_id == 0 and ((i + 1) % report_every == 0):
            pct = int(((i + 1) / k1) * 100)
            print(f"    -> прогресс прогона: {pct}%", flush=True)

    return os.getpid(), candidates


def calibrate_k1() -> int:
    print("[Task 3] Калибровка K1 под целевое время T1 ~ 2.0s...", flush=True)
    probe_k = 50_000
    t0 = time.perf_counter_ns()
    extract_worker((1, probe_k))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9
    k1 = max(500, int((probe_k / elapsed_s) * 2.0))
    print(f"[Task 3] Калибровка завершена за {elapsed_s:.2f}s -> K1 = {k1}", flush=True)
    return k1


def run_trial(p: int, trial: int, k1: int, t1_baseline: float, run_idx: int, total_runs: int) -> float:
    print(f"[Task 3] Запуск [{run_idx}/{total_runs}] p={p}, trial={trial}...", flush=True)
    t_setup_start = time.perf_counter_ns()
    tasks = [(wid, k1) for wid in range(p)]
    executor = ProcessPoolExecutor(max_workers=p)
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    results = list(executor.map(extract_worker, tasks))
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids = sorted({r[0] for r in results})
    merged = []
    for _, cand_list in results:
        merged.extend(cand_list)

    merged.sort(key=lambda item: (item[0], item[1]))

    unique_records = []
    bucket_counts = {}
    prev_tag = None
    for item in merged:
        bucket, tag, wid, idx = item
        if tag != prev_tag:
            unique_records.append(item)
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
            prev_tag = tag

    correlated_pairs = sum(c * (c - 1) // 2 for c in bucket_counts.values() if c > 1)
    top_sig = f"{STUDENT_ID}:{len(unique_records)}:{correlated_pairs}:{unique_records[0][1] if unique_records else 0}"
    state_hash = hashlib.sha256(top_sig.encode()).hexdigest()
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
        "task": "task3_serial_dom",
        "student_id": STUDENT_ID,
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "K1": k1,
        "K_total": p * k1,
        "merged_candidates": len(merged),
        "unique_candidates": len(unique_records),
        "correlated_pairs": correlated_pairs,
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
        f"[Task 3] Готово [{run_idx}/{total_runs}] p={p} trial={trial} | Tp={tp_s:.2f}s "
        f"| T_red={t_red_s:.4f}s | alpha={metrics['alpha_p']:.5f} | S_scaled={metrics['S_scaled']:.4f}",
        flush=True,
    )
    return tp_s


def main():
    k1 = calibrate_k1()
    t1_times = []
    t1_baseline = None
    total_runs = len(WORKERS_LIST) * TRIALS_PER_P
    run_idx = 0

    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            run_idx += 1
            tp = run_trial(p, trial, k1, t1_baseline, run_idx, total_runs)
            if p == 1:
                t1_times.append(tp)
                t1_baseline = sum(t1_times) / len(t1_times)


if __name__ == "__main__":
    main()