#!/usr/bin/env python3
"""Preview and record the external Femto Bolt's RGB stream."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cameras.realsense import create_camera


FPS = 30
SIZE = (1280, 720)
SERIAL = "CL87B530020"


class Recording:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"femto_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        if not self.writer.isOpened():
            self.writer.release()
            raise OSError(f"无法创建录像文件 {self.path}")
        self.started = None
        self.previous = None
        self.frames = 0

    def write(self, frame):
        if self.started is None:
            self.started = frame.received_monotonic
        elapsed = frame.received_monotonic - self.started
        index = round(elapsed * FPS)
        # Keep playback aligned with elapsed time if preview misses a frame.
        while self.frames < index:
            self.writer.write(self.previous)
            self.frames += 1
        if self.frames == index:
            self.writer.write(frame.bgr)
            self.frames += 1
        self.previous = frame.bgr
        return elapsed

    def close(self):
        self.writer.release()


class RecorderWindow:
    def __init__(self, root, camera, directory):
        self.root, self.camera, self.directory = root, camera, directory
        self.recording = None
        self.status = tk.StringVar(value="预览中")
        root.title(f"实验录像 · Femto Bolt · {camera.serial}")
        self.preview = ttk.Label(root)
        self.preview.pack()
        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")
        self.start_button = ttk.Button(controls, text="开始录制", command=self.start_recording)
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(controls, text="停止录制", command=self.stop_recording, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 12))
        ttk.Label(controls, textvariable=self.status).pack(side="left")
        ttk.Label(root, text=f"保存目录  {directory}", padding=(8, 0, 8, 8)).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(0, self.update_preview)

    def start_recording(self):
        try:
            self.recording = Recording(self.directory)
        except (OSError, cv2.error) as exc:
            self.status.set(str(exc))
            return
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("录制中")
        print(f"[record] started {self.recording.path}", flush=True)

    def stop_recording(self):
        if self.recording is None:
            return
        recording, self.recording = self.recording, None
        recording.close()
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set(f"已保存 {recording.path.name}")
        print(f"[record] saved {recording.path} ({recording.frames} frames)", flush=True)

    def update_preview(self):
        try:
            frame = self.camera.read()
            if self.recording is not None:
                elapsed = self.recording.write(frame)
                self.status.set(f"● 录制中  {elapsed:.1f} 秒")
            small = cv2.resize(frame.bgr, (960, 540), interpolation=cv2.INTER_AREA)
            self.image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.preview.configure(image=self.image)
        except (TimeoutError, RuntimeError, cv2.error) as exc:
            self.stop_recording()
            self.start_button.configure(state="disabled")
            self.status.set(f"相机或录像中断  {exc}")
            print(f"[record] {exc}", file=sys.stderr, flush=True)
            return
        self.root.after(1, self.update_preview)

    def close(self):
        self.stop_recording()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path, default=ROOT / "logs" / "experiment_videos")
    args = parser.parse_args()
    with create_camera(backend="orbbec", serial=SERIAL, width=SIZE[0], height=SIZE[1],
                       fps=FPS, enable_depth=False, warmup=10, timeout=2) as camera:
        root = tk.Tk()
        window = RecorderWindow(root, camera, args.save_dir.expanduser().resolve())
        try:
            root.mainloop()
        finally:
            window.stop_recording()


if __name__ == "__main__":
    main()
