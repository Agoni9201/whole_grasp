"""Tests for PersistentCudaWorker lifecycle, reuse, and error recovery."""
from pathlib import Path
import sys
import textwrap

from sim_pipeline.genx_bridge import PersistentCudaWorker


def _write_fake_worker(path: Path) -> Path:
    script = path / "fake_worker.py"
    script.write_text(textwrap.dedent("""\
        import os
        import sys
        from pathlib import Path

        assert sys.argv[1] == "--serve"
        reply_fd = int(sys.argv[2])
        with open(reply_fd, "w", buffering=1) as reply:
            for line in sys.stdin:
                folder = Path(line.strip())
                if (folder / "fail").exists():
                    print("simulated worker failure", file=sys.stderr, flush=True)
                    reply.write("1\\n")
                    sys.exit(1)
                (folder / "pid.txt").write_text(str(os.getpid()))
                reply.write("0\\n")
    """))
    return script


def test_persistent_worker_reuses_process_and_recovers_after_error(tmp_path):
    script = _write_fake_worker(tmp_path)
    worker = PersistentCudaWorker()
    try:
        req1 = tmp_path / "req1"
        req2 = tmp_path / "req2"
        req_fail = tmp_path / "req_fail"
        req3 = tmp_path / "req3"
        for d in (req1, req2, req_fail, req3):
            d.mkdir()
        (req_fail / "fail").write_text("1")

        r1 = worker([sys.executable, str(script), str(req1)], timeout=10)
        r2 = worker([sys.executable, str(script), str(req2)], timeout=10)
        assert r1.returncode == 0
        assert r2.returncode == 0
        pid1 = (req1 / "pid.txt").read_text()
        pid2 = (req2 / "pid.txt").read_text()
        assert pid1 == pid2

        r_fail = worker([sys.executable, str(script), str(req_fail)], timeout=10)
        assert r_fail.returncode == 1
        assert "simulated worker failure" in r_fail.stderr
        assert worker._process is None

        r3 = worker([sys.executable, str(script), str(req3)], timeout=10)
        assert r3.returncode == 0
        pid3 = (req3 / "pid.txt").read_text()
        assert pid3 != pid1
    finally:
        worker.stop()
        assert worker._process is None
