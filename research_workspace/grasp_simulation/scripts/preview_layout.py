#!/usr/bin/env python3
"""Open a MuJoCo viewer for a YAML tabletop layout with live hot-reload on save."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import sys
import time

import mujoco as mj
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_framework.layout_loader import load_layout


def _file_stat(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _normalize_value(value):
    if isinstance(value, list):
        return tuple(_normalize_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _normalize_value(v)) for k, v in value.items()))
    return value


def _structure_signature(layout: dict):
    """Return a hashable signature of scene structure (excluding object poses)."""
    table = layout.get("table", "tilted")
    target = layout.get("target") or {}
    obstacles = layout.get("obstacles") or []

    def _item_sig(name, entry):
        if not isinstance(entry, dict):
            return (name, None)
        return (
            name,
            entry.get("object"),
            entry.get("type"),
            _normalize_value(entry.get("size_m")),
            entry.get("mass_kg"),
            _normalize_value(entry.get("rgba")),
        )

    obs_sigs = tuple(
        sorted(
            (_item_sig(o.get("name"), o) for o in obstacles if isinstance(o, dict)),
            key=lambda item: "" if item[0] is None else str(item[0]),
        )
    )
    return (table, _item_sig("target", target), obs_sigs)


def _save_camera(env):
    if env.viewer is None or not env.viewer.is_running():
        return None
    cam = env.viewer.cam
    return (cam.lookat.copy(), float(cam.azimuth), float(cam.elevation), float(cam.distance))


def _restore_camera(env, cam_state):
    if cam_state is None or env.viewer is None or not env.viewer.is_running():
        return
    lookat, azimuth, elevation, distance = cam_state
    env.viewer.cam.lookat[:] = lookat
    env.viewer.cam.azimuth = azimuth
    env.viewer.cam.elevation = elevation
    env.viewer.cam.distance = distance
    env.viewer.sync()


def _apply_poses_in_place(env, new_env):
    """Update all joint poses/controls in place without reopening the viewer."""
    with env.lock:
        viewer_lock = env.viewer.lock() if env.viewer is not None else nullcontext()
        with viewer_lock:
            mj.mj_resetData(env.model, env.data)
            for j in range(env.model.njnt):
                jname = env.model.joint(j).name
                dst_adr = int(env.model.jnt_qposadr[j])
                src_j = new_env.model.joint(jname)
                src_adr = int(src_j.qposadr.item())
                jtype = env.model.jnt_type[j]
                nq = 7 if jtype == mj.mjtJoint.mjJNT_FREE else (
                    4 if jtype == mj.mjtJoint.mjJNT_BALL else 1
                )
                env.data.qpos[dst_adr:dst_adr + nq] = new_env.data.qpos[src_adr:src_adr + nq]
            env.data.qvel[:] = 0.0
            env.data.ctrl[:] = new_env.data.ctrl
            mj.mj_forward(env.model, env.data)
        if env.viewer is not None and env.viewer.is_running():
            env.viewer.sync()
    env.obstacle_layout = new_env.obstacle_layout
    env.target_object = new_env.target_object


def _read_yaml_with_retry(path: Path):
    """Read raw bytes and parsed YAML, retrying once to ride out editor atomic saves."""
    last_exc = None
    for attempt in range(2):
        try:
            raw = path.read_bytes()
            if not raw.strip():
                raise ValueError("Layout file is empty")
            parsed = yaml.safe_load(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Expected a YAML layout mapping")
            return raw, parsed
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.05)
    raise last_exc


def reload_layout(env, path: Path, current_sig, *, viewer: bool = True):
    """Reload layout from disk, updating poses in-place when structure is unchanged.

    Returns (env, new_sig, mode) where mode is "poses" or "scene".
    """
    _, parsed = _read_yaml_with_retry(path)
    new_sig = _structure_signature(parsed)
    if new_sig == current_sig:
        new_env = load_layout(path, viewer=False)
        try:
            _apply_poses_in_place(env, new_env)
        finally:
            new_env.close()
        return env, new_sig, "poses"

    # Validate the new layout headlessly before closing the live viewer.
    probe = load_layout(path, viewer=False)
    probe.close()
    cam_state = _save_camera(env)
    env.close()
    new_env = load_layout(path, viewer=viewer)
    _restore_camera(new_env, cam_state)
    return new_env, new_sig, "scene"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--no-watch", action="store_true",
                        help="Disable automatic hot-reload when the YAML file is saved.")
    parser.add_argument("--poll-interval", type=float, default=0.1,
                        help="File watch polling interval in seconds (default: 0.1).")
    args = parser.parse_args()
    layout_path = args.layout.resolve()

    env = load_layout(layout_path, viewer=True)
    last_stat = _file_stat(layout_path)
    last_bytes, parsed = _read_yaml_with_retry(layout_path)
    current_sig = _structure_signature(parsed)
    last_check = time.monotonic()

    try:
        watch_note = "" if args.no_watch else " (hot-reload on save)"
        print(f"{args.layout} | {', '.join(env.object_names)}{watch_note}", flush=True)
        while env.viewer.is_running():
            env.step(5)
            if args.no_watch:
                continue
            now = time.monotonic()
            if now - last_check < args.poll_interval:
                continue
            last_check = now
            stat = _file_stat(layout_path)
            if stat is None or stat == last_stat:
                continue
            try:
                raw = layout_path.read_bytes()
            except OSError:
                continue
            if raw == last_bytes:
                last_stat = stat
                continue
            last_stat = stat
            last_bytes = raw
            stamp = datetime.now().strftime("%H:%M:%S")
            try:
                env, current_sig, mode = reload_layout(env, layout_path, current_sig, viewer=True)
                label = "Reloaded poses" if mode == "poses" else "Reloaded scene"
                print(f"[{stamp}] {label}: {', '.join(env.object_names)}", flush=True)
            except Exception as exc:
                print(f"[{stamp}] Reload failed (keeping previous scene): {exc}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
