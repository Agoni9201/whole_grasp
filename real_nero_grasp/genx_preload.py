"""One-shot GenX model preload overlapped with observation, without device I/O."""

import atexit
import json
from pathlib import Path
import subprocess
import time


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
        self.started = time.monotonic()
        self.command, env = graspgenx_worker_launch(args, "--preload", "--gripper-name", self.asset,
            "--seed", str(self.seed), "--preload-ready", str(self.ready_path.resolve()))
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(self.command, env=env, stdin=subprocess.PIPE,
                stdout=log, stderr=subprocess.STDOUT, text=True)
        _WORKERS.add(self)
        print(f"[graspgenx][preload] background model load started pid={self.process.pid}")

    def run(self, request_path, *, timeout, log, scene=None, adapter_context=None):
        request = json.loads(Path(request_path).read_text())
        if request.get("gripper_name", "nero_2f_85") != self.asset or int(request["seed"]) != self.seed:
            self.close()
            raise RuntimeError("Preloaded GenX gripper/seed does not match request")
        if self.used:
            raise RuntimeError("Preloaded GenX worker was already consumed")
        self.used = True
        started = time.monotonic()
        try:
            if self.process.poll() is not None:
                raise subprocess.CalledProcessError(self.process.returncode or 1, self.command)
            self.process.stdin.write(json.dumps({"request_json": str(Path(request_path).resolve())}) + "\n")
            self.process.stdin.flush()
            if scene is not None or adapter_context is not None:
                from .genx_training_log import run_worker_with_state
                run_worker_with_state(self.command, process=self.process, scene=scene,
                    ready=request["training_ready_path"], release=request["training_release_path"],
                    timeout=timeout, adapter_context=adapter_context)
            else:
                self.process.wait(timeout=timeout)
                if self.process.returncode:
                    raise subprocess.CalledProcessError(self.process.returncode, self.command)
            ready = json.loads(self.ready_path.read_text())
            timing = dict(startup_seconds=ready["startup_seconds"],
                          request_seconds=time.monotonic()-started,
                          overlap_seconds=max(started-self.started, 0.))
            print(f"[graspgenx][preload] request completed in {timing['request_seconds']:.3f}s; "
                  f"background startup={timing['startup_seconds']:.3f}s")
            return timing
        finally:
            self.close()
            log.write(self.log_path.read_text(errors="replace"))
            log.flush()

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
    if worker is None:
        worker = GenXPreload(args)
        args._graspgenx_preload = worker
    return worker


def close_graspgenx_preload(args=None):
    workers = list(_WORKERS) if args is None else [getattr(args, "_graspgenx_preload", None)]
    for worker in workers:
        if worker is not None:
            worker.close()


atexit.register(close_graspgenx_preload)
