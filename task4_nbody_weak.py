import hashlib
import math
import multiprocessing as mp
import os
import random
import struct
import time
from multiprocessing import shared_memory
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_gustafson_metrics,
    get_machine_seed,
    get_rusage_snapshot,
)

LOG_PATH = "logs/task4.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TIMESTEPS = 25
DT = 0.005
SOFTENING_SQ = 1e-4
initial_particles_count_ref = [0]


def init_particles(n_particles: int) -> list:
    rng = random.Random(get_machine_seed(0))
    particles = []
    for _ in range(n_particles):
        particles.append((
            rng.uniform(-10.0, 10.0),
            rng.uniform(-10.0, 10.0),
            rng.uniform(-10.0, 10.0),
            rng.uniform(-0.1, 0.1),
            rng.uniform(-0.1, 0.1),
            rng.uniform(-0.1, 0.1),
            rng.uniform(0.5, 2.0),
        ))
    return particles


def compute_slice_step(particles: list, start_idx: int, end_idx: int) -> list:
    n = len(particles)
    updated = []
    soft = SOFTENING_SQ
    dt = DT

    for i in range(start_idx, end_idx):
        xi, yi, zi, vxi, vyi, vzi, mi = particles[i]
        ax = ay = az = 0.0
        for j in range(n):
            if i == j:
                continue
            xj, yj, zj, _, _, _, mj = particles[j]
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            dist_sq = dx * dx + dy * dy + dz * dz + soft
            inv_dist = 1.0 / math.sqrt(dist_sq)
            inv_dist3 = inv_dist * inv_dist * inv_dist
            f = mj * inv_dist3
            ax += dx * f
            ay += dy * f
            az += dz * f

        nvx = vxi + ax * dt
        nvy = vyi + ay * dt
        nvz = vzi + az * dt
        nx = xi + nvx * dt
        ny = yi + nvy * dt
        nz = zi + nvz * dt
        updated.append((nx, ny, nz, nvx, nvy, nvz, mi))
    return updated


def ipc_worker(args: tuple) -> tuple:
    particles, start_idx, end_idx = args
    return os.getpid(), compute_slice_step(particles, start_idx, end_idx)


def hash_particles(particles: list) -> str:
    h = hashlib.sha256()
    for p in particles:
        h.update(struct.pack("<7d", *(round(val, 12) for val in p)))
    return h.hexdigest()


def run_ipc_variant(p: int, n_particles: int, initial_particles: list, t1_baseline: float) -> tuple:
    print(f"[Task 4 - IPC] Запуск p={p}, N={n_particles}...", flush=True)
    t_setup_start = time.perf_counter_ns()
    particles = list(initial_particles)
    chunk = math.ceil(n_particles / p)
    slices = [(i * chunk, min(n_particles, (i + 1) * chunk)) for i in range(p)]
    pool = mp.Pool(processes=p)
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    worker_pids = set()

    for _ in range(TIMESTEPS):
        tasks = [(particles, s, e) for (s, e) in slices]
        step_out = pool.map(ipc_worker, tasks)
        next_particles = []
        for pid, sub in step_out:
            worker_pids.add(pid)
            next_particles.extend(sub)
        particles = next_particles

    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    final_hash = hash_particles(particles)
    pool.close()
    pool.join()
    t_red_end = time.perf_counter_ns()

    t_setup_s = (t_setup_end - t_setup_start) / 1e9
    t_par_s = (t_par_end - t_par_start) / 1e9
    t_red_s = (t_red_end - t_red_start) / 1e9
    tp_s = t_setup_s + t_par_s + t_red_s

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    metrics = compute_gustafson_metrics(p, t1_baseline, tp_s, t_setup_s + t_red_s)
    record = {
        "task": "task4_nbody_weak",
        "student_id": STUDENT_ID,
        "mode": "ipc_pool_map",
        "p": p,
        "W_ratio": round((n_particles ** 2) / (initial_particles_count_ref[0] ** 2), 4),
        "N_particles": n_particles,
        "timesteps": TIMESTEPS,
        "parent_pid": os.getpid(),
        "worker_pids": sorted(worker_pids),
        "T_setup_s": round(t_setup_s, 6),
        "T_parallel_s": round(t_par_s, 6),
        "T_reduce_s": round(t_red_s, 6),
        "Tp_s": round(tp_s, 6),
        **metrics,
        "state_sha256": final_hash,
        "rusage": get_rusage_snapshot(),
        "timestamp_ns": time.time_ns(),
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 4 - IPC] Готово p={p} N={n_particles} | Tp={tp_s:.2f}s | E_weak={metrics['E_weak']:.4f} "
        f"| S_scaled={metrics['S_scaled']:.4f} | hash={final_hash[:12]}",
        flush=True,
    )
    return tp_s, final_hash


def shm_worker_loop(
    worker_id: int,
    shm_a_name: str,
    shm_b_name: str,
    n_particles: int,
    start_idx: int,
    end_idx: int,
    barrier: mp.Barrier,
    pid_queue: mp.Queue,
):
    pid_queue.put(os.getpid())
    shm_a = shared_memory.SharedMemory(name=shm_a_name)
    shm_b = shared_memory.SharedMemory(name=shm_b_name)
    buf_a = memoryview(shm_a.buf).cast("d")
    buf_b = memoryview(shm_b.buf).cast("d")

    soft = SOFTENING_SQ
    dt = DT

    for step in range(TIMESTEPS):
        src = buf_a if (step % 2 == 0) else buf_b
        dst = buf_b if (step % 2 == 0) else buf_a

        for i in range(start_idx, end_idx):
            base_i = i * 7
            xi = src[base_i]
            yi = src[base_i + 1]
            zi = src[base_i + 2]
            vxi = src[base_i + 3]
            vyi = src[base_i + 4]
            vzi = src[base_i + 5]
            mi = src[base_i + 6]

            ax = ay = az = 0.0
            for j in range(n_particles):
                if i == j:
                    continue
                base_j = j * 7
                dx = src[base_j] - xi
                dy = src[base_j + 1] - yi
                dz = src[base_j + 2] - zi
                mj = src[base_j + 6]
                dist_sq = dx * dx + dy * dy + dz * dz + soft
                inv_dist = 1.0 / math.sqrt(dist_sq)
                inv_dist3 = inv_dist * inv_dist * inv_dist
                f = mj * inv_dist3
                ax += dx * f
                ay += dy * f
                az += dz * f

            nvx = vxi + ax * dt
            nvy = vyi + ay * dt
            nvz = vzi + az * dt
            dst[base_i] = xi + nvx * dt
            dst[base_i + 1] = yi + nvy * dt
            dst[base_i + 2] = zi + nvz * dt
            dst[base_i + 3] = nvx
            dst[base_i + 4] = nvy
            dst[base_i + 5] = nvz
            dst[base_i + 6] = mi

        barrier.wait()

    buf_a.release()
    buf_b.release()
    shm_a.close()
    shm_b.close()


def run_shm_variant(p: int, n_particles: int, initial_particles: list, t1_baseline: float) -> tuple:
    print(f"[Task 4 - SHM] Запуск p={p}, N={n_particles}...", flush=True)
    t_setup_start = time.perf_counter_ns()
    nbytes = n_particles * 7 * 8
    shm_a = shared_memory.SharedMemory(create=True, size=nbytes)
    shm_b = shared_memory.SharedMemory(create=True, size=nbytes)

    view_a = memoryview(shm_a.buf).cast("d")
    for idx, pt in enumerate(initial_particles):
        base = idx * 7
        for k in range(7):
            view_a[base + k] = pt[k]
    view_a.release()

    barrier = mp.Barrier(p)
    pid_queue = mp.Queue()
    chunk = math.ceil(n_particles / p)
    procs = []
    for wid in range(p):
        s = wid * chunk
        e = min(n_particles, (wid + 1) * chunk)
        proc = mp.Process(
            target=shm_worker_loop,
            args=(wid, shm_a.name, shm_b.name, n_particles, s, e, barrier, pid_queue),
        )
        procs.append(proc)
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids = sorted(pid_queue.get() for _ in range(p))
    final_shm = shm_b if (TIMESTEPS % 2 == 1) else shm_a
    final_view = memoryview(final_shm.buf).cast("d")
    final_particles = [
        tuple(final_view[i * 7 + k] for k in range(7)) for i in range(n_particles)
    ]
    final_view.release()
    final_hash = hash_particles(final_particles)

    shm_a.close()
    shm_a.unlink()
    shm_b.close()
    shm_b.unlink()
    t_red_end = time.perf_counter_ns()

    t_setup_s = (t_setup_end - t_setup_start) / 1e9
    t_par_s = (t_par_end - t_par_start) / 1e9
    t_red_s = (t_red_end - t_red_start) / 1e9
    tp_s = t_setup_s + t_par_s + t_red_s

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    metrics = compute_gustafson_metrics(p, t1_baseline, tp_s, t_setup_s + t_red_s)
    record = {
        "task": "task4_nbody_weak",
        "student_id": STUDENT_ID,
        "mode": "shared_memory_barrier",
        "p": p,
        "W_ratio": round((n_particles ** 2) / (initial_particles_count_ref[0] ** 2), 4),
        "N_particles": n_particles,
        "timesteps": TIMESTEPS,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "T_setup_s": round(t_setup_s, 6),
        "T_parallel_s": round(t_par_s, 6),
        "T_reduce_s": round(t_red_s, 6),
        "Tp_s": round(tp_s, 6),
        **metrics,
        "state_sha256": final_hash,
        "rusage": get_rusage_snapshot(),
        "timestamp_ns": time.time_ns(),
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 4 - SHM] Готово p={p} N={n_particles} | Tp={tp_s:.2f}s | E_weak={metrics['E_weak']:.4f} "
        f"| S_scaled={metrics['S_scaled']:.4f} | hash={final_hash[:12]}",
        flush=True,
    )
    return tp_s, final_hash


def calibrate_n1() -> int:
    print("[Task 4] Калибровка N1 под целевое время T1 ~ 2.0s...", flush=True)
    probe_n = 250
    pts = init_particles(probe_n)
    t0 = time.perf_counter_ns()
    for _ in range(2):
        pts = compute_slice_step(pts, 0, probe_n)
    elapsed_2_steps = (time.perf_counter_ns() - t0) / 1e9
    est_25_steps = elapsed_2_steps * (TIMESTEPS / 2.0)
    n1 = max(40, int(round(probe_n * math.sqrt(2.0 / est_25_steps))))
    print(f"[Task 4] Калибровка завершена -> N1 = {n1}", flush=True)
    return n1


def main():
    n1 = calibrate_n1()
    initial_particles_count_ref[0] = n1
    t1_ipc = None
    t1_shm = None

    for p in WORKERS_LIST:
        n_p = int(round(math.sqrt(p) * n1))
        pts = init_particles(n_p)
        tp_ipc, hash_ipc = run_ipc_variant(p, n_p, pts, t1_ipc)
        tp_shm, hash_shm = run_shm_variant(p, n_p, pts, t1_shm)

        if p == 1:
            t1_ipc = tp_ipc
            t1_shm = tp_shm

        assert hash_ipc == hash_shm, (
            f"Hash mismatch at p={p}: IPC={hash_ipc} vs SHM={hash_shm}"
        )
        print(f"[Task 4] Хэши IPC и SHM совпали для p={p}: {hash_shm}", flush=True)


if __name__ == "__main__":
    main()