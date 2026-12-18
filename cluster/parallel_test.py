"""Is it faster to train several runs at the same time on one GPU, or one after another?

A measurement, not a training run. `make cluster-run TASK=parity PARALLEL_TEST=1` starts it as
a job. For 1, 2 and 3 runs at once it times the real training loop (looped.train.train, gate
"none", the task's config) and prints the steps per second of all runs together. One run at
once is what a normal job does. The batches are those of a finished curriculum (lengths up to
the longest training length), which is where a real run spends most of its steps.

    PYTHONPATH=. python cluster/parallel_test.py parity [--steps 400] [--at-once 1,2,3]
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

WARM_UP_STEPS = 30


def worker(task: str, steps: int, folder: Path, name: str):
    """One run: warm up, wait until all runs are ready, then time `steps` training steps."""
    from looped.model import LoopedTransformer
    from looped.run import load_config
    from looped.tasks import TASKS
    from looped.train import pick_device, set_seed, train

    config = load_config(task)
    # One curriculum increase per training step, so the curriculum has finished after the first
    # few steps of each call (20 for parity) and the rest are full-size batches.
    config["train"].update(steps=WARM_UP_STEPS, curriculum_interval=1)
    run_dir = folder / f"run_{name}"  # for the training log, which nobody reads
    run_dir.mkdir()
    device = pick_device()
    set_seed(0)
    model = LoopedTransformer(TASKS[task].VOCAB_SIZE, TASKS[task].EMBEDDING, gate="none", **config["model"]).to(device)
    with contextlib.redirect_stdout(io.StringIO()):  # the training loop prints its loss; not needed here
        train(model, TASKS[task], config["train"], run_dir, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    (folder / f"ready_{name}").touch()
    while not (folder / "go").exists():
        time.sleep(0.05)

    config["train"]["steps"] = steps
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        train(model, TASKS[task], config["train"], run_dir, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(json.dumps({"ms_per_step": 1000 * (time.perf_counter() - start) / steps, "device": device.type}))


def gpu_now():
    """(busy in %, memory in use in MiB, memory in total in MiB, name), or None without nvidia-smi."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,name",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        busy, used, total, name = (part.strip() for part in line.splitlines()[0].split(","))
        return float(busy), float(used), float(total), name
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


def measure(task: str, steps: int, at_once: int) -> dict:
    """Start `at_once` runs, let them train at the same time, and return what was measured."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        runs = [subprocess.Popen([sys.executable, __file__, task, "--steps", str(steps), "--worker", f"{folder}:{i}"],
                                 stdout=subprocess.PIPE, text=True) for i in range(at_once)]
        samples, done = [], threading.Event()

        def watch_gpu():  # the GPU's load while the runs train
            while not done.wait(1.0):
                sample = gpu_now()
                if sample:
                    samples.append(sample)

        watcher = threading.Thread(target=watch_gpu)
        try:
            while len(list(folder.glob("ready_*"))) < at_once:
                if any(run.poll() is not None for run in runs):
                    raise SystemExit(f"{at_once} at once: a run stopped during its warm-up. See its error above.")
                time.sleep(0.1)
            watcher.start()
            (folder / "go").touch()
            outputs = [run.communicate()[0] for run in runs]
            if any(run.returncode for run in runs):
                raise SystemExit(f"{at_once} at once: a run failed while it was timed. See its error above.")
            results = [json.loads(output.strip().splitlines()[-1]) for output in outputs]
        finally:
            done.set()
            if watcher.is_alive():
                watcher.join()
            for run in runs:  # after an error, the other runs would wait for the start signal forever
                if run.poll() is None:
                    run.kill()
    ms = sum(result["ms_per_step"] for result in results) / at_once
    return {
        "at_once": at_once,
        "ms_per_step": ms,
        "steps_per_second": at_once * 1000 / ms,
        "gpu_busy": sum(s[0] for s in samples) / len(samples) if samples else None,
        "gpu_memory": max(s[1] for s in samples) if samples else None,
        "device": results[0]["device"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time training with several runs at once on one GPU.")
    parser.add_argument("task")
    parser.add_argument("--steps", type=int, default=400, help="timed training steps per run")
    parser.add_argument("--at-once", default="1,2,3", help="how many runs at the same time, one measurement each")
    parser.add_argument("--worker", default=None, help="used by this script itself: <folder>:<name> of one run")
    args = parser.parse_args()

    if args.worker:
        folder, name = args.worker.rsplit(":", 1)
        worker(args.task, args.steps, Path(folder), name)
        raise SystemExit

    gpu = gpu_now()
    where = f"GPU {gpu[3]} with {gpu[2]:.0f} MiB" if gpu else "no GPU found by nvidia-smi"
    print(f"Parallel test: {args.task}, gate none, {args.steps} timed training steps per run")
    print(f"{where}, {len(os.sched_getaffinity(0))} CPU cores for this job", flush=True)
    rows = [measure(args.task, args.steps, int(n)) for n in args.at_once.split(",")]
    print(f"device: {rows[0]['device']}\n")
    print("runs at once | ms per step, each run | steps per second, all runs | GPU busy | GPU memory in use")
    for row in rows:
        busy = "n/a" if row["gpu_busy"] is None else f"{row['gpu_busy']:.0f}%"
        memory = "n/a" if row["gpu_memory"] is None else f"{row['gpu_memory']:.0f} MiB"
        print(f"{row['at_once']:12d} | {row['ms_per_step']:21.1f} | {row['steps_per_second']:26.1f} | {busy:>8s} | {memory:>17s}")
    alone = rows[0]["steps_per_second"]
    print("\nCompared with one run after another: "
          + ", ".join(f"{row['at_once']} at once = {row['steps_per_second'] / alone:.2f} times the steps per second"
                      for row in rows[1:]))
    print("Above 1.00, running at once saves GPU hours. Below 1.00, one after another is faster.")
