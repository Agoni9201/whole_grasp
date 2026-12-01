"""The recorder never transmits; readiness is published only after binding."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from tools.capture_can_passive import capture, main


def args(tmp_path):
    return SimpleNamespace(output=tmp_path / "raw.jsonl", ready_file=tmp_path / "ready.json",
                           duration=1.0, channel="fake_can", label="offline")


def test_plan_does_not_open_bus_or_create_files(tmp_path):
    assert main(["--output", str(tmp_path / "raw.jsonl")]) == 0
    assert list(tmp_path.iterdir()) == []


def test_bind_failure_never_publishes_ready(tmp_path):
    options = args(tmp_path)

    def fail(**kwargs):
        raise OSError("interface down")

    assert capture(options, fail) == 2
    assert not options.ready_file.exists()
    rows = [json.loads(line) for line in options.output.read_text().splitlines()]
    assert rows[-1]["frames"] == 0
    assert "interface down" in rows[-1]["reason"]


def test_receiver_ready_and_raw_bytes_then_failure_are_retained(tmp_path):
    options = args(tmp_path)
    events = []

    class Receiver:
        def __enter__(self):
            assert not options.ready_file.exists()
            events.append("bound")
            return self

        def __exit__(self, *unused):
            events.append("closed")

        def recv(self, timeout):
            assert json.loads(options.ready_file.read_text())["readiness"] == "receiver_bound"
            if len(events) == 1:
                events.append("frame")
                return SimpleNamespace(timestamp=123.0, arbitration_id=0x251, data=bytes.fromhex("00112233"),
                                       dlc=4, is_rx=True, is_extended_id=False,
                                       is_error_frame=False, is_remote_frame=False, is_fd=False)
            raise OSError("simulated receiver failure")

    def factory(**kwargs):
        assert kwargs == dict(interface="socketcan", channel="fake_can",
                              receive_own_messages=False, ignore_config=True)
        return Receiver()  # no send method: any accidental transmit would fail

    assert capture(options, factory) == 2
    assert events == ["bound", "frame", "closed"]
    rows = [json.loads(line) for line in options.output.read_text().splitlines()]
    frames = [r for r in rows if r["type"] == "frame"]
    assert frames[0]["data_hex"] == "00112233"
    assert rows[-1]["counts_by_id"] == {"0x251": 1}
    assert rows[-1]["capture_program_transmits"] is False


def test_unlimited_capture_stops_when_launcher_parent_changes(tmp_path):
    options = args(tmp_path)
    options.duration = 0
    options.parent_pid = os.getppid() + 1

    class Receiver:
        def __enter__(self): return self
        def __exit__(self, *unused): pass
        def recv(self, timeout):
            raise AssertionError("parent already exited; should not receive")

    assert capture(options, lambda **kwargs: Receiver()) == 2
    summary = json.loads(options.output.read_text().splitlines()[-1])
    assert summary["reason"] == "launcher_parent_exited"
