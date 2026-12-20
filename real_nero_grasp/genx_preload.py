"""Session-scoped GenX model preload overlapped with observation, without device I/O."""

import atexit
import json
from pathlib import Path
import subprocess
import time
import threading
from uuid import uuid4


_WORKERS = set()


class GenXPreload:
    def __init__(self, args):
        from .graspgenx_integration import gripper_asset, graspgenx_worker_launch

        self.asset, _ = gripper_asset(args)
        self.seed = int(args.graspgenx_seed)
        folder = Path(args.save_dir) / "graspgenx_preload"
        folder.mkdir(parents=True, exist_ok=True)
        self.log_path = folder / "worker.log"
        self.ready_path = folder / "ready.json"
        self.ready_path.unlink(missing_ok=True)
        self.used = False
        self.requests = 0
        self._lock = threading.Lock()
        self._log_offset = 0
        self.started = time.monotonic()
        self.command, env = graspgenx_worker_launch(args, "--preload", "--persistent", "--gripper-name", self.asset,
            "--seed", str(self.seed), "--preload-ready", str(self.ready_path.resolve()))
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(self.command, env=env, stdin=subprocess.PIPE,
                stdout=log, stderr=subprocess.STDOUT, text=True)
        _WORKERS.add(self)
        print(f"[graspgenx][preload] background model load started pid={self.process.pid}")

    def run(self, request_path, *, timeout, log, scene=None, adapter_context=None):
        with self._lock:
            if self.used and self.process.poll() is not None:
                raise RuntimeError("Preloaded GenX worker was already consumed")
            done = self.ready_path.with_name(f"done-{uuid4().hex}.json")
            started = time.monotonic()
            try:
                request = json.loads(Path(request_path).read_text())
                if request.get("gripper_name", "nero_2f_85") != self.asset or int(request["seed"]) != self.seed:
                    raise RuntimeError("Preloaded GenX gripper/seed does not match request")
                if self.process.poll() is not None:
                    raise subprocess.CalledProcessError(self.process.returncode, self.command)
                self.used = True
                message = dict(request_json=str(Path(request_path).resolve()), done=str(done.resolve()))
                self.process.stdin.write(json.dumps(message) + "\n")
                self.process.stdin.flush()
                from .genx_training_log import run_worker_with_state
                run_worker_with_state(self.command, process=self.process, scene=scene,
                    ready=request.get("training_ready_path"), release=request.get("training_release_path"),
                    timeout=timeout, adapter_context=adapter_context, done=done)
                ready = json.loads(self.ready_path.read_text())
                self.requests += 1
                if ready.get("persistent"):
                    if not done.is_file() or json.loads(done.read_text())["index"] != self.requests:
                        raise RuntimeError("GenX completion acknowledgement mismatch")
                else:
                    self.close()  # Legacy single-request worker
                timing = dict(startup_seconds=ready["startup_seconds"] if self.requests == 1 else 0.,
                              request_seconds=time.monotonic()-started,
                              overlap_seconds=max(started-self.started, 0.) if self.requests == 1 else 0.)
                print(f"[graspgenx][preload] pid={self.process.pid} request={self.requests} "
                      f"completed in {timing['request_seconds']:.3f}s")
                return timing
            except BaseException:
                self.close()
                raise
            finally:
                done.unlink(missing_ok=True)
                with self.log_path.open("rb") as stream:
                    stream.seek(self._log_offset)
                    log.write(stream.read().decode(errors="replace"))
                    self._log_offset = stream.tell()

    def close(self):
        if self.process.stdin is not None and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        _WORKERS.discard(self)


def start_graspgenx_preload(args):
    if (getattr(args, "grasp_generator", None) != "graspgenx"
            or not getattr(args, "graspgenx_preload", True)):
        return None
    worker = getattr(args, "_graspgenx_preload", None)
    if worker is None or worker.process.poll() is not None:
        if worker is not None:
            worker.close()
        worker = GenXPreload(args)
        args._graspgenx_preload = worker
    return worker


def close_graspgenx_preload(args=None):
    workers = list(_WORKERS) if args is None else [getattr(args, "_graspgenx_preload", None)]
    for worker in workers:
        if worker is not None:
            worker.close()


atexit.register(close_graspgenx_preload)
