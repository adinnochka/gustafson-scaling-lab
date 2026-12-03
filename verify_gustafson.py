import json
import sys
from collections import defaultdict
from pathlib import Path

LOG_FILES = [
    "logs/task1.jsonl",
    "logs/task2.jsonl",
    "logs/task3.jsonl",
    "logs/task4.jsonl",
]

REQUIRED_KEYS = {
    "task",
    "p",
    "W_ratio",
    "parent_pid",
    "worker_pids",
    "T_setup_s",
    "T_parallel_s",
    "T_reduce_s",
    "Tp_s",
    "alpha_p",
    "E_weak",
    "S_scaled",
    "state_sha256",
    "rusage",
}


def main():
    all_records = []
    for path_str in LOG_FILES:
        path = Path(path_str)
        if not path.exists():
            print(f"ERROR: Missing telemetry file {path_str}", file=sys.stderr)
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                print(f"ERROR: Empty telemetry file {path_str}", file=sys.stderr)
                sys.exit(1)
            for idx, line in enumerate(lines, 1):
                rec = json.loads(line)
                missing = REQUIRED_KEYS - set(rec.keys())
                if missing:
                    print(f"ERROR: {path_str}:{idx} missing keys {missing}", file=sys.stderr)
                    sys.exit(1)
                if len(rec["worker_pids"]) != rec["p"]:
                    print(
                        f"ERROR: {path_str}:{idx} expected {rec['p']} worker PIDs, got {len(rec['worker_pids'])}",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                all_records.append(rec)

    t4_hashes = defaultdict(dict)
    for rec in all_records:
        if rec["task"] == "task4_nbody_weak":
            t4_hashes[rec["p"]][rec["mode"]] = rec["state_sha256"]

    for p, modes in sorted(t4_hashes.items()):
        ipc_h = modes.get("ipc_pool_map")
        shm_h = modes.get("shared_memory_barrier")
        if not ipc_h or not shm_h or ipc_h != shm_h:
            print(
                f"ERROR: Task 4 hash mismatch for p={p}: IPC={ipc_h} vs SHM={shm_h}",
                file=sys.stderr,
            )
            sys.exit(1)

    total_wall_s = sum(r["Tp_s"] for r in all_records)

    grouped = defaultdict(list)
    for rec in all_records:
        label = f"{rec['task']} ({rec['mode']})" if "mode" in rec else rec["task"]
        grouped[(label, rec["p"])].append(rec)

    header = (
        f"{'Task / Variant':<40} | {'p':>2} | {'W(p)/W1':>7} | {'Tp (s)':>9} | "
        f"{'alpha_p':>8} | {'E_weak(p)':>9} | {'S_scaled(p)':>11}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for (label, p), recs in grouped.items():
        w_ratio = sum(r["W_ratio"] for r in recs) / len(recs)
        tp_avg = sum(r["Tp_s"] for r in recs) / len(recs)
        alpha_avg = sum(r["alpha_p"] for r in recs) / len(recs)
        e_weak_avg = sum(r["E_weak"] for r in recs) / len(recs)
        s_scaled_avg = sum(r["S_scaled"] for r in recs) / len(recs)
        print(
            f"{label:<40} | {p:>2} | {w_ratio:>7.2f} | {tp_avg:>9.2f} | "
            f"{alpha_avg:>8.5f} | {e_weak_avg:>9.4f} | {s_scaled_avg:>11.4f}"
        )

    print(sep)
    print(f"Total Recorded Execution Time : {total_wall_s:.2f} s ({total_wall_s / 60.0:.2f} min)")
    print("Task 4 IPC vs. SharedMemory   : VERIFIED IDENTICAL SHA-256 HASHES")

    if total_wall_s < 5700.0:
        print(
            f"FAILED GATE: Cumulative runtime {total_wall_s:.2f}s is below 5,700s (95 min) minimum.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("STATUS                        : PASSED ALL VERIFICATION GATES (>= 5,700s)")


if __name__ == "__main__":
    main()