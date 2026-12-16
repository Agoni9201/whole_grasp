"""Run a Stage 1 pick from the initial wrist view."""

import argparse
from dataclasses import asdict
import json

from sim_backend import SimSceneManager, SimWristCamera
from sim_backend.scenes import STANDARD_FAMILIES, TARGET_OBJECTS

from .contracts import ObservationArchive, ObservationFrame
from .executor import UnifiedExecutor
from .generators import HeuristicAntipodalGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STANDARD_FAMILIES, default="S1_Light")
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--target-object", choices=TARGET_OBJECTS)
    parser.add_argument("--body", default="target", help="Body to pick; a non-target body is cleared")
    parser.add_argument("--clear-slot-index", type=int, choices=range(6), default=0)
    parser.add_argument("--table", choices=("tilted", "horizontal"), default="tilted")
    args = parser.parse_args()
    try:
        env = SimSceneManager().build(args.family, args.scene_seed, table=args.table, target_object=args.target_object)
    except ValueError as error:
        parser.error(str(error))
    try:
        if args.body not in env.object_names:
            parser.error(f"{args.body!r} is absent. Available bodies: {', '.join(env.object_names)}")
        archive = ObservationArchive.for_scene(env)
        executor = UnifiedExecutor(env, archive=archive)
        env.advance(1.2)
        with SimWristCamera(env, width=640, height=360) as camera:
            frame = ObservationFrame.from_sim_frame(camera.read(), "initial")
        archive.add_frame(frame)
        target, environment, _ = archive.build_instance_observation_from_archive(env.model.body(args.body).id)
        candidates = HeuristicAntipodalGenerator().generate(
            target, environment, env.table_plane_base, frame.T_base_camera, executor.arm.get_joint_angles())
        result = None
        for candidate in candidates:
            mode = "target" if args.body == "target" else "clear_obstacle"
            result = executor.execute_pick(args.body, candidate, mode, args.clear_slot_index)
            if result.execution_started:
                break
        report = asdict(result) if result is not None else dict(success=False, failure_reason="no_grasp_candidates")
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report["success"] else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
