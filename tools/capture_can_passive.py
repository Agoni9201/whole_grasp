#!/usr/bin/env python3
"""Independent receive-only SocketCAN capture. Never construct a robot driver.

The ready file means the socket is bound and metadata flushed, not that the arm
is enabled or any feedback is fresh. SDK TX may have local loopback disabled;
use sdk_can_trace.jsonl for encoded host sends, not device acknowledgements.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import time


def capture(args, bus_factory):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    start = time.monotonic()
    stop = []
    reason = "duration_complete"
    first = last = None
    previous_handlers = {}

    def request_stop(signum, _frame):
        stop.append(signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, request_stop)
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            def write(row):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                        separators=(",", ":")) + "\n")

            try:
                with bus_factory(interface="socketcan", channel=args.channel,
                                 receive_own_messages=False, ignore_config=True) as bus:
                    metadata = {
                        "type": "metadata", "schema_version": 2,
                        "channel": args.channel, "label": args.label, "pid": os.getpid(),
                        "output": str(args.output.resolve()),
                        "wall_time": time.time(), "monotonic_time": time.monotonic(),
                        "requested_duration_s": args.duration,
                        "capture_program_transmits": False,
                        "readiness": "receiver_bound",
                        "limitations": ["No SDK TX acknowledgement is inferred.",
                                        "Socket drop counters are unavailable; gaps do not prove device loss.",
                                        "received_monotonic_s is userspace receive time, not hardware time."],
                    }
                    write(metadata)
                    stream.flush()
                    if args.ready_file is not None:
                        with args.ready_file.open("x", encoding="utf-8") as ready:
                            json.dump(metadata, ready, ensure_ascii=False)
                            ready.write("\n")
                    print(f"[can-recorder] READY channel={args.channel} output={args.output}", flush=True)
                    next_heartbeat = start
                    while not stop and (args.duration == 0 or time.monotonic() - start < args.duration):
                        parent_pid = getattr(args, "parent_pid", None)
                        if parent_pid is not None and os.getppid() != parent_pid:
                            reason = "launcher_parent_exited"
                            break
                        frame = bus.recv(timeout=0.05)
                        mono = time.monotonic()
                        if frame is not None:
                            counts[f"0x{frame.arbitration_id:X}"] += 1
                            if first is None:
                                first = mono
                            last = mono
                            write({"type": "frame", "can_timestamp_s": frame.timestamp,
                                   "received_monotonic_s": mono, "received_wall_s": time.time(),
                                   "id": frame.arbitration_id, "data_hex": frame.data.hex(),
                                   "dlc": frame.dlc, "is_rx": frame.is_rx,
                                   "is_extended_id": frame.is_extended_id,
                                   "is_error_frame": frame.is_error_frame,
                                   "is_remote_frame": frame.is_remote_frame,
                                   "is_fd": frame.is_fd})
                        if mono >= next_heartbeat:
                            write({"type": "host_sample", "monotonic_time": mono,
                                   "wall_time": time.time(), "loadavg": os.getloadavg(),
                                   "frames": sum(counts.values())})
                            stream.flush()
                            next_heartbeat = mono + 1.0
                    if stop:
                        reason = f"signal_{stop[0]}"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            summary = {"type": "summary", "reason": reason,
                       "capture_program_transmits": False,
                       "frames": sum(counts.values()), "counts_by_id": dict(sorted(counts.items())),
                       "elapsed_s": time.monotonic() - start,
                       "observed_frame_span_s": None if first is None else last - first,
                       "wall_time": time.time(), "monotonic_time": time.monotonic()}
            write(summary)
            stream.flush()
        print(json.dumps({"output": str(args.output), **summary}, ensure_ascii=False), flush=True)
        return 0 if (reason == "duration_complete" or stop) and counts else 2
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--duration", type=float, default=1800)
    parser.add_argument("--parent-pid", type=int,
                        help="Stop this recorder if its launcher parent exits")
    parser.add_argument("--label", default="multiview_mit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    if not (args.duration == 0 or 1 <= args.duration <= 3600):
        parser.error("duration must be 0 (until signal) or between 1 and 3600 seconds")
    if not args.capture:
        print(f"Plan only: receive {args.channel} -> {args.output}; add --capture")
        return 0
    import can
    return capture(args, can.Bus)


if __name__ == "__main__":
    raise SystemExit(main())
