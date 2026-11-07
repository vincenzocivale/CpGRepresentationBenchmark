#!/usr/bin/env python3
"""Run masking-benchmark jobs on the remote GPU host (HOST given as argv[2]), N at a time, driven from hal.

Data stay on hal. Per job: rsync the representation store (+ sidecar) and the config to kingkong, run
`run_masking_benchmark.py --mode all` detached there, poll over ssh, rsync THIS RUN's output sub-tree back to the same
relative path on hal, verify it with a checksum dry run, and only then delete it on kingkong (nothing useful may live only
there). A store is deleted on kingkong when no running job and no pending job (next few) needs it.
Idempotent: done-markers in outputs/logs/remote_queue_done/; a still-running remote job is re-attached, never relaunched.
Jobs file: one `name config_path` per line (# = comment).
  setsid nohup python scripts/run_remote_queue_host.py JOBS_FILE HOST NSLOTS >> outputs/logs/remote_queue_HOST.log 2>&1 < /dev/null &
"""
import subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HOST, RROOT, RLOG = sys.argv[2], "cpgbench/repo", "cpgbench/logs"
RPY = {"dune": "~/miniconda3/envs/cpg-repr-benchmark/bin/python"}.get(HOST, "~/cpgbench/venv/bin/python")
DONE = ROOT / "outputs/logs/remote_queue_done"
DONE.mkdir(parents=True, exist_ok=True)
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", HOST]
LOCK = threading.Lock()
RUNNING = {}  # name -> store path (for store refcounting)
STORE_LOCKS = {}  # store path -> lock (jobs sharing a store stage it once)


def log(*a):
    print(time.strftime("%a %b %d %H:%M:%S"), *a, flush=True)


def ssh(cmd, check=True):
    r = subprocess.run([*SSH, cmd], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"ssh failed ({r.returncode}): {cmd}\n{r.stderr}")
    return r


def rsync(src, dst, *extra):
    subprocess.run(["rsync", "-a", "--partial", *extra, src, dst], check=True, cwd=ROOT)


def remote_state(name):
    """running | rc=<n> | none | unreachable"""
    r = ssh(f"cd ~/{RLOG} 2>/dev/null && (grep -h '^RC=' {name}.log 2>/dev/null | tail -n1; "
            f"[ -f {name}.pid ] && kill -0 $(cat {name}.pid) 2>/dev/null && echo RUNNING)", check=False)
    out = r.stdout.split()
    if r.returncode == 255:
        return "unreachable"
    if any(o.startswith("RC=") for o in out):
        return [o for o in out if o.startswith("RC=")][-1].lower()
    if "RUNNING" in out:
        return "running"
    # no RC line and not running: a finished run still prints RUN_DIR= (the RC writer may have been killed with its ssh session)
    r2 = ssh(f"grep -c '^RUN_DIR=' ~/{RLOG}/{name}.log 2>/dev/null", check=False)
    return "rc=0" if r2.stdout.strip() not in ("", "0") else "none"


def best_gpu():
    """Index of the remote GPU with the most free memory (shared hosts); '' (all visible) if nvidia-smi fails."""
    r = ssh("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", check=False)
    rows = [l.split(",") for l in r.stdout.splitlines() if l.count(",") == 1]
    return max(rows, key=lambda x: int(x[1]))[0].strip() if rows else ""


def run_sub(cfg):
    """Output sub-tree of ONE run: <root>/<task>/<dataset>/<representation>/<track>/seed_<seed> (run_store layout)."""
    e, r = cfg["experiment"], cfg["representation"]
    return f"{e['output_root']}/{e['task']}/{cfg['dataset']['name']}/{r['name']}/{r.get('track', 'native_frozen')}/seed_{cfg['training']['seed']}"


def job(name, cfg_rel, upcoming_stores):
    if (DONE / name).exists():
        return name, "already done"
    cfg = yaml.safe_load((ROOT / cfg_rel).read_text())
    store = cfg["representation"]["store_h5"]
    if "FILL" in str(cfg["representation"].get("provenance", {}).get("sha256", "")).upper():
        return name, "SKIPPED (sha256 placeholder: store not extracted yet)"
    sub = run_sub(cfg)
    with LOCK:
        RUNNING[name] = store
    try:
        st = remote_state(name)
        while st == "unreachable":
            log(HOST, "unreachable, retry in 5 min"); time.sleep(300); st = remote_state(name)
        if st == "none":
            log("stage", name, store)
            ssh(f"mkdir -p ~/{RROOT}/{Path(store).parent} ~/{RROOT}/{Path(cfg_rel).parent} ~/{RLOG}")
            with LOCK:
                sl = STORE_LOCKS.setdefault(store, threading.Lock())
            with sl:
                rsync(store, f"{HOST}:{RROOT}/{store}")
                if (ROOT / f"{store}.json").exists():
                    rsync(f"{store}.json", f"{HOST}:{RROOT}/{store}.json")
            rsync(cfg_rel, f"{HOST}:{RROOT}/{cfg_rel}")
            # B1 lookup arms need the adapter hook wrapper (pass-through otherwise)
            script = "run_b1b2_arm.py" if cfg["representation"].get("locus_adapter") else "run_masking_benchmark.py"
            gpu = best_gpu()
            ssh(f"nohup setsid bash -c \"cd ~/{RROOT} && (CUDA_VISIBLE_DEVICES={gpu} PYTHONPATH=src sh -c 'echo \\$\\$ > ~/{RLOG}/{name}.pid; exec {RPY} scripts/{script} "
                f"--config {cfg_rel} --mode all' > ~/{RLOG}/{name}.log 2>&1; echo RC=\\$? >> ~/{RLOG}/{name}.log)\" > /dev/null 2>&1 < /dev/null &")
            log("started", name, f"script={script} gpu={gpu}")
            time.sleep(30)
        misses = 0
        while True:
            st = remote_state(name)
            if st.startswith("rc="):
                break
            misses = misses + 1 if st == "none" else 0
            if misses > 3:
                return name, "FAILED: remote process vanished without RC"
            time.sleep(120)
        if st != "rc=0":
            return name, f"FAILED {st} (remote log kept in {HOST}:{RLOG}/{name}.log)"
        log("fetch results", name)
        (ROOT / "outputs/logs/remote_queue_logs").mkdir(parents=True, exist_ok=True)
        (ROOT / sub).mkdir(parents=True, exist_ok=True)  # hal has rsync 3.1.3 (no --mkpath)
        rsync(f"{HOST}:{RROOT}/{sub}/", f"{sub}/")
        rsync(f"{HOST}:{RLOG}/{name}.log", "outputs/logs/remote_queue_logs/")
        chk = subprocess.run(["rsync", "-anc", "--itemize-changes", f"{HOST}:{RROOT}/{sub}/", f"{sub}/"],
                             capture_output=True, text=True, cwd=ROOT)
        if chk.returncode or chk.stdout.strip():
            return name, f"VERIFY FAILED, remote left untouched: {chk.stdout[:200]} {chk.stderr[:200]}"
        (DONE / name).write_text(time.ctime())
        ssh(f"rm -rf ~/{RROOT}/{sub} ~/{RLOG}/{name}.log ~/{RLOG}/{name}.pid", check=False)
        with LOCK:
            RUNNING.pop(name, None)
            if store not in RUNNING.values() and store not in upcoming_stores(name):
                ssh(f"rm -f ~/{RROOT}/{store} ~/{RROOT}/{store}.json", check=False)
        return name, "done (results verified on hal, remote freed)"
    finally:
        with LOCK:
            RUNNING.pop(name, None)


def main(jobs_file, slots):
    assert HOST in ("theflash", "lechuck", "dune"), HOST
    jobs = [l.split()[:2] for l in Path(jobs_file).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    order = [n for n, _ in jobs]

    def upcoming_stores(me):  # stores needed by the next not-done jobs after `me` (look-ahead = slots)
        i, out = order.index(me), set()
        for n, c in jobs[i + 1:]:
            if not (DONE / n).exists() and len(out) < slots + 2:
                out.add(yaml.safe_load((ROOT / c).read_text())["representation"]["store_h5"])
        return out

    with ThreadPoolExecutor(slots) as ex:
        def safe(j):  # one failing job must not stop the others
            try:
                return job(j[0], j[1], upcoming_stores)
            except Exception as e:  # noqa: BLE001
                return j[0], f"ERROR {type(e).__name__}: {str(e)[:200]}"

        for n, msg in ex.map(safe, jobs):
            log(n, "->", msg)
    log("QUEUE_DONE")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
