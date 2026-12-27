import argparse
import os
import subprocess
import sys
import time

import torch

from choose import decide
from common import load_json, log, save_json

HERE = os.path.dirname(os.path.abspath(__file__))


def settings(job, out):
    args = job.get("args", {})
    if not any(str(v).startswith("@") for v in args.values()):
        return args
    path = os.path.join(out, "choice.json")
    if not os.path.exists(path):
        return None
    choice = load_json(path)
    return {k: choice[v[1:]] if str(v).startswith("@") else v for k, v in args.items()}


def command(job, data, out, deadline):
    folder = os.path.join(out, job["name"])
    if job["kind"] == "eval":
        os.makedirs(folder, exist_ok=True)
        cmd = ["evaluate.py", "--data", data, "--checkpoint"] + [os.path.join(out, n, "final.pt") for n in job["of"]]
        return cmd + ["--out", os.path.join(folder, "result.json"), "--part", job.get("part", "test")]
    cmd = ["train.py", "--data", data, "--out", folder, "--stage", job["kind"], "--deadline", str(deadline)]
    if job.get("init"):
        cmd += ["--init", os.path.join(out, job["init"], "final.pt")]
    for k, v in settings(job, out).items():
        cmd += [f"--{k}", str(v)]
    return cmd


def finished(job, out):
    return os.path.exists(os.path.join(out, job["name"], "result.json" if job["kind"] == "eval" else "done.json"))


def ready(job, out):
    need = job.get("of") or ([job["init"]] if job.get("init") else [])
    return settings(job, out) is not None and all(os.path.exists(os.path.join(out, n, "done.json")) for n in need)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--half", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = load_json(a.jobs)
    slots = a.slots or max(1, torch.cuda.device_count())
    running, failed, paused = {}, {}, set()
    while True:
        for gpu, (job, proc, began) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[gpu]
            log("finished" if code == 0 else f"exit {code}", job["name"], f"after {(time.time() - began) / 60:.1f} min")
            if code == 3:
                paused.add(job["name"])
            elif code:
                failed[job["name"]] = failed.get(job["name"], 0) + 1
        busy = {j["name"] for j, _, _ in running.values()}
        waiting = [j for j in jobs if not finished(j, a.out) and j["name"] not in busy | paused and failed.get(j["name"], 0) < 2]
        if time.time() < a.deadline - 240:
            for gpu in range(slots):
                if gpu in running:
                    continue
                job = next((j for j in waiting if ready(j, a.out)), None)
                if job is None:
                    break
                waiting.remove(job)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % max(1, torch.cuda.device_count())), OMP_NUM_THREADS="1")
                proc = subprocess.Popen([sys.executable] + command(job, a.data, a.out, a.deadline), cwd=HERE, env=env)
                running[gpu] = (job, proc, time.time())
                log("start", job["name"], "on gpu", gpu)
        elif running and time.time() > a.deadline + 600:
            for job, proc, _ in running.values():
                proc.terminate()
        idle = not running and not any(ready(j, a.out) for j in waiting)
        trials = [j for j in waiting + [r[0] for r in running.values()] if j["name"].startswith("p_")]
        if a.half and (idle or not trials) and not os.path.exists(os.path.join(a.out, "choice.json")):
            decide(a.out, a.half)
            continue
        if not running and (idle or time.time() >= a.deadline - 240):
            break
        time.sleep(3)
    left = [j["name"] for j in jobs if not finished(j, a.out)]
    save_json(os.path.join(a.out, "status.json"), {"left": left, "failed": failed})
    log("left", left, "failed", failed)


if __name__ == "__main__":
    main()
