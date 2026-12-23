"""与工作站的 CFD 队列共用 GPU 锁。未部署队列的机器可直接运行。"""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

QUEUE = Path("L:/Willis_P62_20261214/control/queue.json")
LOCK = Path("L:/Willis_Q30_20261213/slot2/gpu.lock")


def solver_waiting():
    try:
        jobs = json.loads(QUEUE.read_bytes())["cases"]
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"无法确认求解队列状态 {QUEUE}") from error
    return any(
        not job["finished"] and job.get("stage") in {"reserved", "checks", "gpu", "gpu_wait"}
        for job in jobs
    )


@contextmanager
def gpu_slot():
    if os.name != "nt" or not (LOCK.exists() or QUEUE.exists()):
        yield
        return
    import msvcrt

    with LOCK.open("r+b") as stream:
        announced = False
        while True:
            if not solver_waiting():
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    pass
                else:
                    try:
                        if not solver_waiting():
                            yield
                            return
                    finally:
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            if not announced:
                print("等待 GPU，优先保留现有求解和训练任务。", flush=True)
                announced = True
            time.sleep(1.0)
