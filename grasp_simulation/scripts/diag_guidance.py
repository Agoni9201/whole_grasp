"""Measure guidance against MuJoCo open-gripper collisions from the initial view."""

import argparse
from collections import Counter
from copy import copy
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from sim_backend.env import transform
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework.layout_loader import load_layout
from sim_pipeline import genx_bridge
from sim_pipeline.common import ASSET_TCP, dump
from sim_pipeline.config_loader import load_grasp_config


COLLISION_DEPTH_MM = .5
SAMPLE_MARGIN_MM = 8.
JAW_GAP_MM = 15.
PAIRING_KEYS = ("initial_noise_sha256", "checkpoint_sha256", "model_centered_points_sha256")
STAGE2 = dict(w_obs=1., clip_norm=.05, s_min=2, s_max=12, guidance_scale=.15)
STAGE3 = dict(w_obs=12., clip_norm=.15, s_min=5, s_max=16, guidance_scale=3.)
STAGE4_LAYOUTS = ("apple_clutter", "real_cucumber_clutter", "real_tomato_corridor")
STAGE4_SEEDS = (42, 43, 44)
STAGE4_MODES = ("unsigned_points", "sdf")
EXPA_LAYOUTS = (*STAGE4_LAYOUTS, "real_banana_between_packs")
EXPA_BASELINE = "stage4_sdf"
EXPA_PILOT = {
    "a1_asset": ("asset", ((1.5, 6.), (2., 7.5), (2., 9.))),
    "a2_tcp": ("tcp", ((1., 3.), (1.5, 5.5), (2., 8.))),
}


def diagnostic_worker(directory, *, baseline, trace_gradients, settings):
    """Instrument only the throwaway worker used by this diagnostic."""
    worker = Path(genx_bridge.__file__).with_name("gpu_worker.py")
    source = worker.read_text()
    trace_additions = {
        "    guide_steps = []\n": "    guidance_diag = []\n",
        "            return table + obstacle + support\n": """\
            term_grad = {
                name: float(torch.autograd.grad(term.sum(), v, retain_graph=True)[0].abs().mean())
                if term.requires_grad else 0.
                for name, term in (("table", table), ("obstacle", obstacle), ("support", support))
            }
            nearest = dist.detach().amin(dim=1) if sdf is None and len(obstacles) else None
            guidance_diag.append(dict(
                timestep=s, mean_abs_grad=term_grad,
                fraction_within_8mm=float((nearest < .008).float().mean()) if nearest is not None else 0.,
                fraction_sweep_vertices_within_8mm=float((dist < .008).float().mean()) if nearest is not None else 0.,
                min_distance_mm=float(nearest.min()) * 1000 if nearest is not None else None,
            ))
""",
        "        guide_steps.append(float(clipped.norm(dim=1).mean()))\n": """\
        guidance_diag[-1].update(
            mean_delta_norm=guide_steps[-1],
            mean_applied_xyz_mm=float((improved-x0)[:, :3].norm(dim=1).mean())
                * 1000 / abs(genx.generator.kappa),
        )
""",
    }
    report_anchor = '    (folder/"model.json").write_text(json.dumps(report,allow_nan=False))\n'
    replacements = {
        report_anchor: """\
    report.update(diag_obstacles=obstacles.cpu().tolist(), diag_vertices=verts.cpu().tolist(),
                  diag_obstacle_pool_size=len(obs))
""" + ("    report['guidance_diag'] = guidance_diag\n" if trace_gradients else "") + report_anchor
    }
    if settings is not None:
        replacements["    guidance = ONLINE_GUIDANCE\n"] = (
            "    guidance = type(ONLINE_GUIDANCE)("
            + ", ".join(f"{key}={settings[key]!r}" for key in ("w_obs", "s_min", "s_max"))
            + f", clip_pos={settings['clip_norm']!r}, clip_rot={settings['clip_norm']!r}"
            + ")\n"
        )
    if trace_gradients:
        for anchor, addition in trace_additions.items():
            replacements[anchor] = addition + anchor if "return table" in anchor else anchor + addition
    if baseline:
        replacements["    guidance = ONLINE_GUIDANCE\n"] = (
            "    guidance = type(ONLINE_GUIDANCE)(w_obs=1., clip_pos=.05, clip_rot=.05, s_min=2, s_max=12)\n"
        )
        replacements.update({
            '        verts = tensor(gripper_vertices(root/"assets/x_grippers/nero_2f_100/coll_mesh.obj"))\n': """\
        import trimesh
        mesh = root/"assets/x_grippers/nero_2f_100/coll_mesh.obj"
        raw = np.asarray(trimesh.load_mesh(mesh, process=False).vertices)
        if len(raw) > 128:
            low = np.argsort(raw[:, 2], kind="stable")[:32]
            remaining = np.setdiff1d(np.arange(len(raw)), low)
            raw = raw[np.r_[low, uniform_sample(remaining, 96)]]
        verts = tensor(raw)
""",
            "        obstacles = tensor(farthest_point_sample(obs, 384))\n":
                "        obstacles = tensor(uniform_sample(obs, 384))\n",
            '                dist = torch.cdist(sweep - obstacle_origin, centered_obstacles,\n'
            '                                   compute_mode="use_mm_for_euclid_dist").amin(2)\n':
                '                dist = torch.cdist(sweep,obstacles,compute_mode="donot_use_mm_for_euclid_dist").amin(2)\n',
        })
    for anchor, replacement in replacements.items():
        if source.count(anchor) != 1:
            raise RuntimeError(f"Worker instrumentation anchor changed: {anchor.strip()}")
        source = source.replace(anchor, replacement)
    temporary_worker = Path(directory) / worker.name
    temporary_worker.write_text(source)
    return worker, temporary_worker


def sampler_options(config):
    return dict(generator="E2", checkpoint=config["stage1_ckpt"], strength=config["residual_strength"],
                **{key: config[key] for key in ("seed", "count", "passes", "topk")})


def generate_guided(inputs, options, scale, *, baseline=False, trace=False, settings=None):
    if scale <= 0:
        raise ValueError("The guided diagnostic needs a positive guidance scale")
    with TemporaryDirectory(prefix="diag-guidance-") as directory:
        worker, temporary_worker = diagnostic_worker(
            directory, baseline=baseline, trace_gradients=trace, settings=settings)

        def run_diagnostic(command, **kwargs):
            if Path(command[1]) != worker:
                raise RuntimeError("Expected the isolated GPU worker")
            return subprocess.run([command[0], str(temporary_worker), *command[2:]], **kwargs)

        with patch.object(genx_bridge, "subprocess", SimpleNamespace(run=run_diagnostic)):
            return genx_bridge.generate(*inputs, guidance_scale=scale, eta_pos=scale, eta_rot=scale,
                                        pivot_mode="asset", obstacle_mode="unsigned_points", **options)


def check_pairing(plain_info, info):
    for key in PAIRING_KEYS:
        if plain_info[key] != info[key]:
            raise RuntimeError(f"Pairing check failed: {key}")


def replay_gradients(inputs, options, grasps, info, *, baseline=False, settings=None):
    traced, traced_info = generate_guided(
        inputs, options, info["guidance_scale"], baseline=baseline, trace=True, settings=settings)
    check_pairing(info, traced_info)
    shifts = [pose_shift(before, after) for before, after in zip(grasps, traced, strict=True)]
    return traced_info["guidance_diag"], {key: max(shift[key] for shift in shifts) for key in shifts[0]}


class OpenGripperCollision:
    """Run the executor's contact test on only the rigidly placed open gripper."""

    def __init__(self, env):
        self.model = copy(env.model)
        self.data = mj.MjData(self.model)
        self.data.qpos[:] = env.data.qpos
        self.data.joint("gripper_joint1").qpos[:] = .05
        self.data.joint("gripper_joint2").qpos[:] = -.05
        mj.mj_kinematics(self.model, self.data)
        link = self.data.body("nero_link7")
        flange = self.data.body("nero_gripper_flange")
        world_link = transform(link.xpos, link.xmat)
        link_flange = np.linalg.inv(world_link) @ transform(flange.xpos, flange.xmat)
        self.link_world = np.linalg.inv(world_link)
        self.world_base = env.T_world_base
        self.asset_flange = ASSET_TCP @ np.linalg.inv(env.T_link7_tcp) @ link_flange
        self.flange = self.model.body("nero_gripper_flange")
        self.gripper = {body for body in range(self.model.nbody)
                        if self.model.body(body).name.startswith("nero_gripper_")}
        self.obstacles = {self.model.body(name).id: name for name in env.object_names if name != "target"}
        self.target_geoms = self.collision_geoms(self.model.body("target").id)
        self.jaw_geoms = [self.collision_geoms(self.model.body(f"nero_gripper_link{i}").id) for i in (1, 2)]

    def collision_geoms(self, body):
        enabled = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
        return np.flatnonzero((self.model.geom_bodyid == body) & enabled)

    def place(self, pose):
        flange = self.link_world @ self.world_base @ pose @ self.asset_flange
        self.flange.pos[:] = flange[:3, 3]
        self.flange.quat[:] = Rotation.from_matrix(flange[:3, :3]).as_quat()[[3, 0, 1, 2]]
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_collision(self.model, self.data)

    def contact_depths_mm(self):
        depths = {}
        for contact in self.data.contact:
            if contact.dist >= 0.:
                continue
            first, second = self.model.geom_bodyid[contact.geom]
            if second in self.gripper:
                first, second = second, first
            if first in self.gripper and second in self.obstacles:
                name = self.obstacles[second]
                depths[name] = max(depths.get(name, 0.), float(-1000 * contact.dist))
        return depths

    def finger_target_mm(self):
        # Measure the open jaws against the same collision geometry used by MuJoCo.
        # Penetrating or touching geometry has zero separation.
        return [1000 * max(0., min(mj.mj_geomDistance(self.model, self.data, finger, target, 1., None)
                                  for finger in jaw for target in self.target_geoms))
                for jaw in self.jaw_geoms]


def measure_contact(row, collision):
    collision.place(np.asarray(row["pose_base_asset"]))
    depth = collision.contact_depths_mm()
    return dict(collision_depth_mm=depth, collides=max(depth.values(), default=0.) > COLLISION_DEPTH_MM,
                finger_target_mm=collision.finger_target_mm())


def measure(row, collision, vertices, worker_tree, pool_tree):
    pose = np.asarray(row["pose_base_asset"])
    points = vertices @ pose[:3, :3].T + pose[:3, 3]

    def minimum(tree):
        return float(tree.query(points)[0].min() * 1000) if tree.n else None

    return dict(measure_contact(row, collision), worker_min_mm=minimum(worker_tree), pool_min_mm=minimum(pool_tree))


def detected(row, key):
    return row[key] is not None and row[key] <= SAMPLE_MARGIN_MM


def pose_shift(before, after):
    if any(before[key] != after[key] for key in ("sample_index", "sampler_pass")):
        raise RuntimeError("Sampler output indices do not match")
    first, second = (np.asarray(row["pose_base_asset"]) for row in (before, after))
    angle = Rotation.from_matrix(second[:3, :3] @ first[:3, :3].T).magnitude()
    return dict(translation_mm=float(np.linalg.norm(second[:3, 3] - first[:3, 3]) * 1000),
                rotation_deg=float(np.rad2deg(angle)))


def expa_pose_shift(before, after, target_center):
    shift = pose_shift(before, after)
    first, second = (np.asarray(row["pose_base_asset"]) @ ASSET_TCP for row in (before, after))
    first_tcp, second_tcp = first[:3, 3], second[:3, 3]
    return dict(shift, tcp_translation_mm=float(np.linalg.norm(second_tcp - first_tcp) * 1000),
                tcp_target_radial_change_mm=float(1000 * (np.linalg.norm(second_tcp - target_center)
                                                         - np.linalg.norm(first_tcp - target_center))))


def summarize_mode(rows, grasps, info):
    gaps = np.asarray([row["finger_target_mm"] for row in rows])
    good_contact = (gaps <= JAW_GAP_MM).all(axis=1)
    collision_free = np.array([not row["collides"] for row in rows])
    poses = np.asarray([grasp["pose_base_asset"] for grasp in grasps])
    first, second = np.triu_indices(len(poses), k=1)
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    angles = (rotations[first].inv() * rotations[second]).magnitude() if len(first) else []
    metrics = dict(
        grasps=len(rows),
        mujoco_collisions=sum(row["collides"] for row in rows),
        collision_free=int(collision_free.sum()),
        collision_free_good_contact=int((collision_free & good_contact).sum()),
        finger_target_mean_mm=float(gaps.mean()),
        finger_target_median_mm=float(np.median(gaps)),
        both_jaws_within_15mm=float(good_contact.mean()),
        mean_pairwise_translation_mm=float(1000 * pdist(poses[:, :3, 3]).mean()) if len(first) else None,
        mean_pairwise_rotation_deg=float(np.rad2deg(angles).mean()) if len(first) else None,
        inference_s=info["inference_s"],
        load_s=info["load_s"],
        wall_s=info["wall_s"],
    )
    if "worker_min_mm" in rows[0]:
        metrics.update(sampled_hits=sum(detected(row, "worker_min_mm") for row in rows),
                       misses=sum(row["collides"] and not detected(row, "worker_min_mm") for row in rows),
                       misses_full_pool=sum(row["collides"] and not detected(row, "pool_min_mm") for row in rows))
    return metrics


def distance(value):
    return "n/a" if value is None else f"{value:.3f}"


METRICS_HEADER = ("collisions | collision-free | collision-free & good contact | "
                  "jaw mean / median (mm) | both jaws <=15 mm | pairwise mm / deg | inference (s)")


def metric_cells(metrics):
    counts = ("mujoco_collisions", "collision_free", "collision_free_good_contact")
    return (" | ".join(f"{metrics[key]}/{metrics['grasps']}" for key in counts)
            + f" | {metrics['finger_target_mean_mm']:.3f} / {metrics['finger_target_median_mm']:.3f}"
            + f" | {metrics['both_jaws_within_15mm']:.1%}"
            + f" | {distance(metrics['mean_pairwise_translation_mm'])} / {distance(metrics['mean_pairwise_rotation_deg'])}"
            + f" | {metrics['inference_s']:.3f}")


def print_summary(report, output):
    print(f"apple_clutter step=0 | {report['sampling']} | seeds scene={report['scene_seed']}, diffusion={report['seed']} | "
          f"target/env points {report['target_points']}/{report['env_points']} | "
          f"obstacle pool {report['obstacle_pool']} → {report['worker_obstacle_points']} | "
          f"{report['gripper_samples']} vertices")
    if report["timesteps"]:
        shift = report["trace_replay_max_shift"]
        print(f"Guided gradient replay | max pose shift {shift['translation_mm']:.3f} mm / {shift['rotation_deg']:.3f} deg")
        print("t | mean absolute gradient (table obstacle support) | mean delta norm | applied xyz mm | grasps / sweep points <8mm | min mm")
    for row in report["timesteps"][:20]:
        terms = row["mean_abs_grad"]
        print(f"{row['timestep']:2d} | " + " ".join(f"{terms[name]:.3e}" for name in ("table", "obstacle", "support"))
              + f" | {row['mean_delta_norm']:.3e} | {row['mean_applied_xyz_mm']:.4f}"
              f" | {row['fraction_within_8mm']:6.1%} / {row['fraction_sweep_vertices_within_8mm']:5.2%}"
              f" | {distance(row['min_distance_mm'])}")
    if len(report["timesteps"]) > 20:
        print("Remaining timesteps in JSON.")
    pairs = report["pairs"]
    print(f"mode | {METRICS_HEADER} | sampled hits (≤8 mm) | misses (sampled / full pool)")
    for mode in ("unguided", "guided"):
        metrics = report["metrics"][mode]
        counts = Counter(name for pair in pairs for name, depth in pair[mode]["collision_depth_mm"].items()
                         if depth > COLLISION_DEPTH_MM)
        print(f"{mode:8s} | {metric_cells(metrics)} "
              f"| {metrics['sampled_hits']}/{metrics['grasps']} "
              f"| {metrics['misses']} / {metrics['misses_full_pool']} {dict(counts)}")
    resolved = sum(pair["unguided"]["collides"] and not pair["guided"]["collides"] for pair in pairs)
    introduced = sum(pair["guided"]["collides"] and not pair["unguided"]["collides"] for pair in pairs)
    print(f"Collision flips by sample index | {resolved} resolved, {introduced} introduced")
    print("Paired shift (median / mean / max) | " + " | ".join(
        f"{' / '.join(f'{value:.3f}' for value in (np.median(values), np.mean(values), max(values)))} {unit}"
        for unit, values in (("mm", [pair["translation_mm"] for pair in pairs]),
                             ("deg", [pair["rotation_deg"] for pair in pairs]))))
    print(f"Per-grasp shifts and distances in {output}")


def measure_pair(inputs, collision, plain, guided, plain_info, info, *, sampling, scene_seed):
    check_pairing(plain_info, info)
    target, environment, _, plane, _ = inputs
    center = np.asarray(info["T_base_genx_centered_camera"])[:3, 3]
    environment = np.asarray(environment, dtype=np.float32)
    pool = environment[(environment @ plane[:3] + plane[3] > .006)
                       & (np.linalg.norm(environment - center, axis=1) < .22)]
    if len(pool) != info["diag_obstacle_pool_size"]:
        raise RuntimeError("Recreated obstacle pool disagrees with worker")
    worker_tree = cKDTree(np.asarray(info["diag_obstacles"]).reshape(-1, 3))
    pool_tree = cKDTree(pool)
    vertices = np.asarray(info["diag_vertices"]).reshape(-1, 3)
    pairs = []
    for before, after in zip(plain, guided, strict=True):
        pairs.append(dict(sample_index=before["sample_index"], sampler_pass=before["sampler_pass"],
                          **pose_shift(before, after),
                          unguided=measure(before, collision, vertices, worker_tree, pool_tree),
                          guided=measure(after, collision, vertices, worker_tree, pool_tree)))
    metrics = dict(unguided=summarize_mode([p["unguided"] for p in pairs], plain, plain_info),
                   guided=summarize_mode([p["guided"] for p in pairs], guided, info))
    return dict(sampling=sampling, scene_seed=scene_seed, seed=info["seed"],
                checkpoint=info["checkpoint"], **{key: info[key] for key in PAIRING_KEYS},
                kappa=info["identity"]["kappa"], residual_strength=info["strength"],
                parameters=info["guidance_parameters"],
                target_points=len(target), env_points=len(environment), obstacle_pool=len(pool),
                gripper_samples=len(vertices), worker_obstacle_points=worker_tree.n,
                metrics=metrics, timesteps=[], pairs=pairs)


def stage3_points():
    yield STAGE2
    # An 8–24× multiplier brackets the Stage 2 obstacle/support gradient ratio of 0.065.
    for w_obs, scale, clip in product((8., 16., 24.), (.15, .5, 1., 1.5, 2.), (.05, .15)):
        yield dict(w_obs=w_obs, clip_norm=clip, s_min=2, s_max=12, guidance_scale=scale)


def meets_constraints(metrics, baseline):
    return (
        all(metrics[key] <= baseline[key] + 1. for key in ("finger_target_mean_mm", "finger_target_median_mm"))
        and metrics["both_jaws_within_15mm"] >= baseline["both_jaws_within_15mm"]
        and all(metrics[key] >= .9 * baseline[key] for key in
                ("mean_pairwise_translation_mm", "mean_pairwise_rotation_deg"))
        and metrics["inference_s"] <= 1.5 * baseline["inference_s"]
    )


def rank_point(point):
    metrics = point["metrics"]
    settings = point["parameters"]
    return (metrics["collision_free_good_contact"], metrics["collision_free"],
            -metrics["finger_target_mean_mm"], -(settings["s_max"] - settings["s_min"]),
            -settings["guidance_scale"], -metrics["inference_s"])


def scale_refinements(narrow, wider):
    if narrow["guidance_scale"] == 2.:
        yield dict(narrow, guidance_scale=2.5)
        yield dict(narrow, guidance_scale=3.)
        yield dict(wider, guidance_scale=2.5)
        # Probe halfway to the neighboring weight on the higher-scale shoulder.
        neighbor = 20. if narrow["w_obs"] == 16. else 16.
        yield dict(narrow, w_obs=neighbor, guidance_scale=2.5)


def point_line(point):
    params = point["parameters"]
    return (f"{params['w_obs']:5g} | {params['clip_norm']:5g} | {params['guidance_scale']:5g} | "
            f"{params['s_min']}–{params['s_max']:<2} | {metric_cells(point['metrics'])} | "
            f"{'yes' if point['meets_constraints'] else 'no'}")


def gradient_ratio(timesteps):
    obstacle = sum(step["mean_abs_grad"]["obstacle"] for step in timesteps)
    support = sum(step["mean_abs_grad"]["support"] for step in timesteps)
    return obstacle / support if support else None


def good_contact_losses(pairs):
    return sum(max(pair["unguided"]["finger_target_mm"]) <= JAW_GAP_MM <
               max(pair["guided"]["finger_target_mm"]) for pair in pairs)


def contact_refinements():
    # Reduce the obstacle weight or clip near the high-scale contact-loss boundary.
    for w_obs, clip, scale, s_max in (
        (12., .15, 3., 12), (12., .05, 3., 12), (8., .05, 3., 12), (16., .05, 3., 12),
        (16., .15, 2.75, 12), (12., .15, 3.5, 12), (12., .15, 3., 18),
    ):
        yield dict(w_obs=w_obs, clip_norm=clip, s_min=2, s_max=s_max, guidance_scale=scale)


def window_refinements():
    for weight, scale, first, last in ((12., 3., 5, 12), (12., 3., 5, 18),
                                       (16., 2., 5, 12), (12., 2., 3, 12),
                                       (12., 3., 6, 18), (12., 3., 5, 16), (16., 2.5, 5, 15)):
        yield dict(w_obs=weight, clip_norm=.15, s_min=first, s_max=last, guidance_scale=scale)


def check_stage2_checkpoint(inputs, collision, options, stage2_checkpoint, scene_seed, candidates, log):
    deployment_options = dict(options, checkpoint=stage2_checkpoint)
    plain, plain_info = genx_bridge.generate(*inputs, guidance_scale=0., **deployment_options)
    checks = []
    log("Configured Stage 2 checkpoint | good contact and diversity checked against its unguided baseline")
    for candidate in sorted(candidates, key=lambda item: rank_point(item[0]), reverse=True):
        sweep_point, stage3, selected_grasps, selected_info = candidate
        if (sweep_point["metrics"]["collision_free_good_contact"] <=
                stage3["metrics"]["unguided"]["collision_free_good_contact"]):
            continue
        params = sweep_point["parameters"]
        guided, info = generate_guided(inputs, deployment_options, params["guidance_scale"], settings=params)
        report = measure_pair(inputs, collision, plain, guided, plain_info, info,
                              sampling="Stage 3", scene_seed=scene_seed)
        metrics = report["metrics"]["guided"]
        baseline = report["metrics"]["unguided"]
        point = dict(parameters=params, metrics=metrics, good_contact_lost=good_contact_losses(report["pairs"]),
                     meets_constraints=meets_constraints(metrics, baseline))
        checks.append(point)
        log(f"{point_line(point)} | {point['good_contact_lost']}")
        if (point["meets_constraints"] and point["good_contact_lost"] == 0
                and metrics["mujoco_collisions"] < baseline["mujoco_collisions"]
                and metrics["collision_free_good_contact"] >= baseline["collision_free_good_contact"]):
            trace, shift = replay_gradients(inputs, options, selected_grasps, selected_info, settings=params)
            ratio = gradient_ratio(trace)
            sweep_point["obstacle_support_gradient_ratio"] = ratio
            log(f"Stage 1 weighted obstacle/support gradient ratio | {ratio:.3f}")
            if .5 <= ratio <= 1.5:
                stage3.update(timesteps=trace, trace_replay_max_shift=shift, obstacle_support_gradient_ratio=ratio)
                return sweep_point, stage3, dict(
                    checkpoint=report["checkpoint"], checkpoint_sha256=report["checkpoint_sha256"],
                    unguided=baseline, stage3_candidate=metrics, refinement_sweep=checks,
                    stage3_good_contact_lost=point["good_contact_lost"])
    raise RuntimeError("No sweep point met the gradient and contact criteria on both checkpoints")


def run_stage3(args, inputs, collision, options, plain, plain_info, stage2_checkpoint):
    if (args.scene_seed, options["seed"], options["count"], options["passes"]) != (0, 42, 32, 1):
        raise ValueError("Stage 3 sweep expects scene seed 0, diffusion seed 42, and one pass of 32 grasps")
    header = f"w_obs | clip | scale | steps | {METRICS_HEADER} | aggregate guardrails | good contacts lost"
    points = []
    with args.sweep_table.open("w", buffering=1) as table:
        def log(line):
            print(line, flush=True)
            print(line, file=table)

        log("apple_clutter step=0 | scene seed=0 | diffusion seed=42 | penetration >0.5 mm")
        log("Constraints relative to unguided | jaw mean/median <= +1 mm, both jaws >= baseline rate, "
            "translation and rotation diversity >= 90%, inference <= 1.5x.")
        log(header)

        def evaluate(settings):
            scale = settings["guidance_scale"]
            guided, info = generate_guided(inputs, options, scale, settings=settings)
            if info["guidance_parameters"] != settings:
                raise RuntimeError("Worker used different guidance settings from the sweep point")
            report = measure_pair(inputs, collision, plain, guided, plain_info, info,
                                  sampling="Stage 3", scene_seed=args.scene_seed)
            metrics = report["metrics"]["guided"]
            base = report["metrics"]["unguided"]
            if not points:
                log(f"unguided | {metric_cells(base)}")
            point = dict(parameters=settings, metrics=metrics, meets_constraints=meets_constraints(metrics, base),
                         good_contact_lost=good_contact_losses(report["pairs"]))
            log(f"{point_line(point)} | {point['good_contact_lost']}")
            points.append(point)
            return point, report, guided, info

        best = None
        contact_preserving = []

        def consider(candidate):
            nonlocal best
            point = candidate[0]
            if not point["meets_constraints"]:
                return
            if best is None or rank_point(point) > rank_point(best[0]):
                best = candidate
            if point["good_contact_lost"] == 0:
                contact_preserving.append(candidate)

        for settings in stage3_points():
            consider(evaluate(settings))
        if best is None:
            raise RuntimeError("No sweep point met the baseline contact, diversity and runtime constraints")
        narrow_params = best[0]["parameters"]
        wider_params = dict(narrow_params, s_max=18)
        consider(evaluate(wider_params))
        for settings in scale_refinements(narrow_params, wider_params):
            consider(evaluate(settings))
        if best[0]["good_contact_lost"]:
            for settings in contact_refinements():
                if all(settings != point["parameters"] for point in points):
                    consider(evaluate(settings))
            for settings in window_refinements():
                consider(evaluate(settings))
        if not contact_preserving:
            raise RuntimeError("No sweep point preserved contact for all initially good-contact grasps")
        point, report, stage2_check = check_stage2_checkpoint(
            inputs, collision, options, stage2_checkpoint, args.scene_seed, contact_preserving, log)
        report.update(parameters=point["parameters"], sweep=points, configured_checkpoint_check=stage2_check,
                      selection_constraints=dict(max_jaw_mean_and_median_increase_mm=1.,
                                                 min_both_jaws_rate_ratio=1., min_diversity_ratio=.9,
                                                 max_inference_time_ratio=1.5, max_good_contact_losses=0),
                      collision_depth_threshold_mm=COLLISION_DEPTH_MM, good_contact_threshold_mm=JAW_GAP_MM,
                      layout="apple_clutter", step=0)
        log(f"Selected | {point_line(point)} | {point['good_contact_lost']}")
        if not args.trace_gradients:
            report["timesteps"] = []
    return report


def capture_inputs(env):
    env.advance(1.2)
    bridge = ActivePerceptionBridge(env)
    bridge._capture("center_r0")
    observation = bridge._observe(env.model.body("target").id, None, None, {"perception": 0.})
    return (observation.target_points_base, observation.environment_points_base, bridge.arm.get_joint_angles(),
            env.table_plane_base, bridge.archive.frames[-1].T_base_camera)


def max_depth(row):
    return max(row["collision_depth_mm"].values(), default=0.)


def median_or_none(values):
    return float(np.median(values)) if len(values) else None


def penetration_changes(pairs, reference, mode):
    still = [(max_depth(pair[reference]), max_depth(pair[mode])) for pair in pairs
             if pair[reference]["collides"] and pair[mode]["collides"]]
    worsened = sum(after > before for before, after in still)
    return dict(still_colliding=len(still), worsened=worsened,
                worsening_rate=worsened / len(still) if still else None,
                median_still_colliding_depth_mm=median_or_none([after for _, after in still]),
                resolved=sum(pair[reference]["collides"] and not pair[mode]["collides"] for pair in pairs),
                introduced=sum(not pair[reference]["collides"] and pair[mode]["collides"] for pair in pairs))


def summarize_stage4(runs):
    pairs = [pair for run in runs for pair in run["pairs"]]
    by_mode = {}
    for mode in ("unguided", *STAGE4_MODES):
        rows = [pair[mode] for pair in pairs]
        depths = [max_depth(row) for row in rows if row["collides"]]
        gaps = np.asarray([row["finger_target_mm"] for row in rows])
        good_contact = (gaps <= JAW_GAP_MM).all(axis=1)
        metrics = dict(
            grasps=len(rows), mujoco_collisions=len(depths), collision_rate=len(depths) / len(rows),
            mean_collisions_per_32=len(depths) / len(runs),
            median_collision_depth_mm=median_or_none(depths),
            collision_free_good_contact=sum(bool(good) and not row["collides"]
                                            for good, row in zip(good_contact, rows, strict=True)),
            finger_target_mean_mm=float(gaps.mean()),
            finger_target_median_mm=float(np.median(gaps)),
            both_jaws_within_15mm=float(good_contact.mean()),
        )
        for key in ("mean_pairwise_translation_mm", "mean_pairwise_rotation_deg", "inference_s"):
            metrics[key] = float(np.mean([run["metrics"][mode][key] for run in runs]))
        metrics["penetration_vs_unguided"] = penetration_changes(pairs, "unguided", mode)
        by_mode[mode] = metrics
    return dict(metrics=by_mode, sdf_vs_unsigned_points=penetration_changes(pairs, *STAGE4_MODES))


def run_stage4(args, options):
    if (options["count"], options["passes"], options["topk"]) != (32, 1, 32):
        raise ValueError("Stage 4 uses the Stage 3 configuration of one pass of 32 grasps and topk=32")
    runs = []
    for layout_index, layout in enumerate(STAGE4_LAYOUTS):
        env = load_layout(ROOT / "layouts" / f"{layout}.yaml", scene_seed=args.scene_seed)
        try:
            inputs = capture_inputs(env)
            collision = OpenGripperCollision(env)
            for seed_index, seed in enumerate(STAGE4_SEEDS):
                # Alternate A/B order to reduce systematic timing bias.
                order = STAGE4_MODES if (layout_index + seed_index) % 2 == 0 else STAGE4_MODES[::-1]
                grasps, info = {}, {}
                for mode in ("unguided", *order):
                    scale = 0. if mode == "unguided" else STAGE3["guidance_scale"]
                    grasps[mode], info[mode] = genx_bridge.generate(
                        *inputs, guidance_scale=scale, obstacle_mode="unsigned_points" if mode == "unguided" else mode,
                        eta_pos=scale, eta_rot=scale, pivot_mode="asset",
                        **dict(options, seed=seed))
                    if mode != "unguided" and (info[mode]["guidance_parameters"] != STAGE3
                                                or info[mode]["gripper_samples"] != 256):
                        raise RuntimeError(f"{mode} used different guidance settings from Stage 3")
                    if len(grasps[mode]) != 32:
                        raise RuntimeError(f"{mode} did not return 32 candidates")
                for mode in STAGE4_MODES:
                    check_pairing(info["unguided"], info[mode])
                pairs = []
                for plain, points, sdf in zip(*(grasps[mode] for mode in ("unguided", *STAGE4_MODES)), strict=True):
                    pair = dict(sample_index=plain["sample_index"], sampler_pass=plain["sampler_pass"],
                                shift_from_unguided=dict(unsigned_points=pose_shift(plain, points),
                                                         sdf=pose_shift(plain, sdf)),
                                shift_sdf_vs_unsigned_points=pose_shift(points, sdf))
                    for mode, grasp in zip(("unguided", *STAGE4_MODES), (plain, points, sdf), strict=True):
                        pair[mode] = dict(measure_contact(grasp, collision),
                                          pose_base_asset=grasp["pose_base_asset"], genx_score=grasp["genx_score"])
                    pairs.append(pair)
                timing = {mode: {key: info[mode][key] for key in ("obstacle_build_s", "sdf_stats", "load_s", "wall_s")}
                          for mode in grasps}
                timing["sdf_build_and_query_forward_s"] = (timing["sdf"]["obstacle_build_s"]
                                                          + timing["sdf"]["sdf_stats"]["query_forward_s"])
                reference = info["unsigned_points"]
                run = dict(layout=layout, seed=seed, execution_order=["unguided", *order],
                           target_points=len(inputs[0]), env_points=len(inputs[1]),
                           T_base_camera=inputs[4], table_plane_base=inputs[3],
                           **{key: reference[key] for key in PAIRING_KEYS}, timing=timing, pairs=pairs,
                           metrics={mode: summarize_mode([pair[mode] for pair in pairs], grasps[mode], info[mode])
                                    for mode in grasps})
                run.update(summarize_stage4([run]))
                runs.append(run)
                print(f"{layout} seed {seed} | Stage 3 {run['metrics']['unsigned_points']['mujoco_collisions']}/32 | "
                      f"Stage 4 {run['metrics']['sdf']['mujoco_collisions']}/32 | "
                      f"SDF build {1000 * timing['sdf']['obstacle_build_s']:.1f} ms + "
                      f"GPU query {1000 * timing['sdf']['sdf_stats']['query_forward_s']:.1f} ms", flush=True)
        finally:
            env.close()

    return dict(
        sampling="Stage 3 unsigned points vs Stage 4 four-state SDF", scene_seed=args.scene_seed,
        seeds=STAGE4_SEEDS, layouts=STAGE4_LAYOUTS, checkpoint=reference["checkpoint"],
        checkpoint_sha256=reference["checkpoint_sha256"], device=reference["device"],
        torch_version=reference["torch_version"], residual_strength=reference["strength"],
        parameters=STAGE3, gripper_samples=256, sampler=dict(count=32, passes=1, topk=32),
        collision_depth_threshold_mm=COLLISION_DEPTH_MM, good_contact_threshold_mm=JAW_GAP_MM,
        definitions=dict(
            collision="Maximum final-pose MuJoCo gripper-to-nontarget-object penetration exceeds 0.5 mm.",
            worsening="Strictly greater maximum penetration among matched indices colliding in both modes.",
            contact="Both open jaw distances to the target are at most 15 mm.",
            aggregation="Pool grasp counts, depth medians and jaw distances. Average per-run diversity and timing.",
            inference="Wall time for denoising and obstacle preparation, including SDF construction and upload.",
            query_timing="CUDA event time for SDF forward penalty over all active steps. Inference includes backward.",
        ),
        runs=runs, by_layout={layout: summarize_stage4([run for run in runs if run["layout"] == layout])
                              for layout in STAGE4_LAYOUTS},
        overall=summarize_stage4(runs),
    )


def expa_step(pivot_mode, eta_pos, eta_rot):
    return dict(pivot_mode=pivot_mode, eta_pos=eta_pos, eta_rot=eta_rot,
                clip_pos=STAGE3["clip_norm"], clip_rot=STAGE3["clip_norm"])


def expa_generate(inputs, options, seed, step=None, *, trace=False):
    grasps, info = genx_bridge.generate(
        *inputs, **dict(options, seed=seed), obstacle_mode="sdf", trace_guidance=trace,
        guidance_scale=STAGE3["guidance_scale"] if step else 0., **(step or {}))
    if len(grasps) != 32:
        raise RuntimeError("Experiment A requires 32 candidates per method and run")
    if step and (info["guidance_parameters"] != STAGE3 or info["guidance_step"] != step
                 or info["gripper_samples"] != 256 or info["sdf_stats"] is None
                 or len(info["guidance_gradient_norms"]) != 12):
        raise RuntimeError("Worker guidance differs from the fixed Experiment A protocol")
    return grasps, info


def expa_pilot(inputs, collision, options, baseline_step):
    seed = STAGE4_SEEDS[0]
    grasps, baseline_info = expa_generate(inputs, options, seed, baseline_step, trace=True)
    offset_mm = ASSET_TCP[:3, 3] * 1000
    raw = baseline_info["raw_guidance_gradient_norms"]
    identity = baseline_info["identity"]
    if (identity["grasp_repr"], identity["kappa"]) != ("r3_so3", 3.27):
        raise RuntimeError("Unexpected Experiment A pose representation")
    if [entry["timestep"] for entry in raw] != list(range(16, 4, -1)):
        raise RuntimeError("Unexpected Experiment A guidance timesteps")
    norms = np.asarray([entry["pos_rot"] for entry in raw]).reshape(-1, 2)
    verification = dict(
        grasp_repr=identity["grasp_repr"], kappa=identity["kappa"], rotation_radians_per_code=np.pi,
        asset_tcp_offset_mm=offset_mm, lever_arm_mm=float(np.linalg.norm(offset_mm)),
        raw_gradient_norms=dict(mean=norms.mean(axis=0), median=np.median(norms, axis=0),
                                maximum=norms.max(axis=0), samples=len(norms), per_step=raw),
    )
    print("r3_so3 | position = 3.27 × meters | rotation = rotation vector in radians / π", flush=True)
    print(f"Asset-origin pivot | configured TCP lever arm {verification['lever_arm_mm']:.2f} mm", flush=True)
    print(f"Raw mean |grad_pos|={norms[:, 0].mean():.5f} vs |grad_rot|={norms[:, 1].mean():.5f} "
          f"across {len(norms)} paired gradients (apple seed {seed}, before clipping)", flush=True)
    baseline = summarize_mode([measure_contact(row, collision) for row in grasps], grasps, baseline_info)
    settings, points = {}, {}
    for name, (pivot, candidates) in EXPA_PILOT.items():
        points[name] = []
        for eta_pos, eta_rot in candidates:
            step = expa_step(pivot, eta_pos, eta_rot)
            grasps, info = expa_generate(inputs, options, seed, step)
            check_pairing(baseline_info, info)
            metrics = summarize_mode([measure_contact(row, collision) for row in grasps], grasps, info)
            points[name].append(dict(step=step, metrics=metrics))
            print(f"Pilot {name} η=({eta_pos:g}, {eta_rot:g}) | "
                  f"{metrics['collision_free_good_contact']}/32 effective | "
                  f"{metrics['both_jaws_within_15mm']:.1%} both jaws | "
                  f"{metrics['mujoco_collisions']}/32 collisions", flush=True)

        def rank(point):
            metrics = point["metrics"]
            return (metrics["collision_free_good_contact"], metrics["both_jaws_within_15mm"],
                    -metrics["mujoco_collisions"], -metrics["finger_target_mean_mm"])

        settings[name] = max(points[name], key=rank)["step"]
    return settings, dict(layout=EXPA_LAYOUTS[0], seed=seed, baseline=baseline, points=points,
                          **{key: baseline_info[key] for key in PAIRING_KEYS}), verification


def expa_run(inputs, collision, options, layout, seed, steps, order):
    grasps, info = {}, {}
    for name in order:
        grasps[name], info[name] = expa_generate(inputs, options, seed, steps.get(name))
    reference = info["unguided"]
    for name in steps:
        check_pairing(reference, info[name])
        if info[name]["sdf_stats"]["state_counts"] != info[EXPA_BASELINE]["sdf_stats"]["state_counts"]:
            raise RuntimeError("Four-state occupancy changed within a paired run")
    target_center = reference["T_base_genx_centered_camera"]
    target_center = np.asarray(target_center)[:3, 3]
    names = ("unguided", *steps)
    pairs = []
    for matched in zip(*(grasps[name] for name in names), strict=True):
        before = matched[0]
        pair = dict(sample_index=before["sample_index"], sampler_pass=before["sampler_pass"])
        for name, row in zip(names, matched, strict=True):
            pair[name] = dict(measure_contact(row, collision), pose_base_asset=row["pose_base_asset"],
                              genx_score=row["genx_score"])
        pair["shift_vs_unguided"] = {name: expa_pose_shift(before, row, target_center)
                                     for name, row in zip(names, matched, strict=True) if name in steps}
        pair["shift_vs_stage4_sdf"] = {name: expa_pose_shift(matched[1], row, target_center)
                                       for name, row in zip(names, matched, strict=True) if name in steps}
        pairs.append(pair)
    return dict(layout=layout, seed=seed, target_points=len(inputs[0]), env_points=len(inputs[1]),
                T_base_camera=inputs[4], table_plane_base=inputs[3], target_center_base_m=target_center,
                **{key: reference[key] for key in PAIRING_KEYS}, pairs=pairs, execution_order=order,
                metrics={name: summarize_mode([pair[name] for pair in pairs], grasps[name], info[name])
                         for name in names},
                timing={name: {key: info[name][key] for key in ("obstacle_build_s", "sdf_stats", "load_s", "wall_s")}
                        for name in names},
                worker={key: reference[key] for key in ("device", "torch_version", "checkpoint", "strength")})


def summarize_expa(runs, steps):
    pairs = [pair for run in runs for pair in run["pairs"]]
    summary = {}
    for name in steps:
        depths = [max_depth(pair[name]) for pair in pairs if pair[name]["collides"]]
        gaps = np.asarray([pair[name]["finger_target_mm"] for pair in pairs])
        metrics = dict(
            grasps=len(pairs),
            effective_grasps=sum(run["metrics"][name]["collision_free_good_contact"] for run in runs),
            mujoco_collisions=len(depths), collision_rate=len(depths) / len(pairs),
            collisions_per_32=len(depths) / len(runs), median_collision_depth_mm=median_or_none(depths),
            finger_target_mean_mm=float(gaps.mean()), finger_target_median_mm=float(np.median(gaps)),
            both_jaws_within_15mm=float((gaps <= JAW_GAP_MM).all(axis=1).mean()),
            penetration_vs_unguided=penetration_changes(pairs, "unguided", name),
            penetration_vs_stage4_sdf=penetration_changes(pairs, EXPA_BASELINE, name),
        )
        metrics["effective_rate"] = metrics["effective_grasps"] / len(pairs)
        for key in ("mean_pairwise_translation_mm", "mean_pairwise_rotation_deg", "inference_s"):
            metrics[key] = float(np.mean([run["metrics"][name][key] for run in runs]))
        for reference in ("shift_vs_unguided", "shift_vs_stage4_sdf"):
            shifts = [pair[reference][name] for pair in pairs]
            metrics[reference] = {key: float(np.mean([shift[key] for shift in shifts])) for key in shifts[0]}
        summary[name] = metrics
    return summary


def expa_decision(runs, overall, by_layout, steps):
    reference = overall[EXPA_BASELINE]
    checks = {}
    for name in steps:
        if name == EXPA_BASELINE:
            continue
        metrics = overall[name]
        differences = [run["metrics"][name]["collision_free_good_contact"]
                       - run["metrics"][EXPA_BASELINE]["collision_free_good_contact"]
                       for run in runs if (run["layout"], run["seed"]) != (EXPA_LAYOUTS[0], STAGE4_SEEDS[0])]
        # Swap methods within each matched layout/seed block under the null.
        observed = sum(differences)
        p = sum(sum(sign * diff for sign, diff in zip(signs, differences)) >= observed
                for signs in product((-1, 1), repeat=len(differences))) / 2**len(differences)
        unseen = by_layout[EXPA_LAYOUTS[-1]]
        checks[name] = dict(
            effective_gain=metrics["effective_grasps"] - reference["effective_grasps"],
            effective_gain_excluding_pilot=observed, paired_one_sided_p_excluding_pilot=p,
            unseen_effective_gain=unseen[name]["effective_grasps"] - unseen[EXPA_BASELINE]["effective_grasps"],
            passes=(metrics["effective_grasps"] > reference["effective_grasps"] and p <= .025
                    and unseen[name]["effective_grasps"] >= unseen[EXPA_BASELINE]["effective_grasps"]
                    and metrics["both_jaws_within_15mm"] >= reference["both_jaws_within_15mm"]
                    and all(metrics[key] <= reference[key] + 1. for key in
                            ("finger_target_mean_mm", "finger_target_median_mm"))
                    and all(metrics[key] >= .95 * reference[key] for key in
                            ("mean_pairwise_translation_mm", "mean_pairwise_rotation_deg"))),
        )
    selected = max((name for name, check in checks.items() if check["passes"]),
                   key=lambda name: checks[name]["effective_gain"], default=None)
    return dict(selected=selected, checks=checks, one_sided_p_cutoff=.025,
                max_jaw_mean_or_median_increase_mm=1., min_pairwise_diversity_ratio=.95,
                min_overall_both_jaws_rate_change=0., min_unseen_effective_gain=0)


def run_expa(args, options):
    options = dict(options, count=32, passes=1, topk=32)
    steps = {EXPA_BASELINE: expa_step("asset", 3., 3.)}
    runs = []
    for layout in EXPA_LAYOUTS:
        env = load_layout(ROOT / "layouts" / f"{layout}.yaml", scene_seed=args.scene_seed)
        try:
            inputs = capture_inputs(env)
            collision = OpenGripperCollision(env)
            if not runs:
                chosen, pilot, verification = expa_pilot(inputs, collision, options, steps[EXPA_BASELINE])
                steps.update(chosen)
                print(f"Selected pilot points {chosen}", flush=True)
            names = ("unguided", *steps)
            for seed in STAGE4_SEEDS:
                offset = len(runs) % len(names)
                order = names[offset:] + names[:offset]
                run = expa_run(inputs, collision, options, layout, seed, steps, order)
                for name, metrics in summarize_expa([run], steps).items():
                    run["metrics"][name].update(metrics)
                runs.append(run)
                counts = " | ".join(
                    f"{name} {run['metrics'][name]['effective_grasps']}/32 effective, "
                    f"{run['metrics'][name]['mujoco_collisions']}/32 collisions" for name in steps)
                print(f"{layout} seed {seed} | {counts}", flush=True)
        finally:
            env.close()
    by_layout = {layout: summarize_expa([run for run in runs if run["layout"] == layout], steps)
                 for layout in EXPA_LAYOUTS}
    overall = summarize_expa(runs, steps)
    return dict(
        experiment="A: decoupled translation and rotation on the Stage 4 four-state SDF",
        scene_seed=args.scene_seed, diffusion_seeds=STAGE4_SEEDS, layouts=EXPA_LAYOUTS, unseen_layout=EXPA_LAYOUTS[-1],
        **runs[0]["worker"], checkpoint_sha256=runs[0]["checkpoint_sha256"], obstacle_mode="sdf",
        fixed_parameters=STAGE3, sampler=dict(count=32, passes=1, topk=32), gripper_samples=256,
        steps=steps, verification=verification, pilot=pilot, runs=runs, by_layout=by_layout, overall=overall,
        decision=expa_decision(runs, overall, by_layout, steps),
        definitions=dict(
            checkpoint="The same frozen Stage 1 checkpoint and residual strength as the Stage 4 SDF report.",
            effective="Final pose with no nontarget MuJoCo penetration over 0.5 mm and both open jaws within 15 mm.",
            penetration="Maximum final-pose obstacle depth; report the median over colliding grasps and worsening "
                        "relative to paired indices that collide under both the method and reference.",
            aggregation="Pool grasp counts, depths, jaw gaps and individual pose shifts. Average per-run diversity "
                        "and wall time measured during denoising and obstacle preparation.",
            shift="Geodesic rotation and asset-origin displacement, with TCP displacement and signed change in its "
                  "distance to the observed target centroid. All shifts use matched sample indices.",
            pilot="One apple seed; select each family by effective count, both-jaw rate, fewer collisions, "
                  "then lower jaw mean. Exclude this layout/seed pair from the decision p-value.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path,
                        help="Override the Stage 1 checkpoint for a single diagnostic")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="Use Stage 0 mesh and obstacle sampling")
    mode.add_argument("--stage3-sweep", action="store_true", help="Sweep obstacle weight, scale, clip, and window")
    mode.add_argument("--stage4-sdf", action="store_true", help="Compare unsigned points and SDF on three layouts")
    mode.add_argument("--exp-a-rotation", action="store_true",
                      help="Compare asset and TCP rotation pivots with the fixed Stage 4 SDF")
    parser.add_argument("--trace-gradients", action=argparse.BooleanOptionalAction, default=True,
                        help="Replay the selected setting for per-timestep gradients (enabled by default)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sweep-table", type=Path, default=ROOT / "outputs/diag_guidance_stage3_sweep.txt")
    args = parser.parse_args()
    if (args.stage3_sweep or args.stage4_sdf or args.exp_a_rotation) and args.checkpoint is not None:
        parser.error("Stage 3, Stage 4 and Experiment A comparisons use the configured Stage 1 checkpoint")
    output_name = ("diag_guidance_expA_rotation.json" if args.exp_a_rotation else
                   "diag_guidance_stage4_sdf.json" if args.stage4_sdf else
                   "diag_guidance_stage3.json" if args.stage3_sweep else "diag_guidance.json")
    output = args.output or ROOT / "outputs" / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    config = load_grasp_config(ROOT / "config/grasp_config.yaml")
    options = sampler_options(config)
    if args.exp_a_rotation:
        dump(output, run_expa(args, options))
        print(f"Experiment A results in {output}")
        return
    if args.stage4_sdf:
        dump(output, run_stage4(args, options))
        print(f"Per-seed and aggregated results in {output}")
        return
    if args.checkpoint is not None:
        options["checkpoint"] = args.checkpoint.resolve()
    env = load_layout(ROOT / "layouts/apple_clutter.yaml", scene_seed=args.scene_seed)
    try:
        inputs = capture_inputs(env)
        collision = OpenGripperCollision(env)
        plain, plain_info = genx_bridge.generate(*inputs, guidance_scale=0., **options)
        if args.stage3_sweep:
            args.sweep_table.parent.mkdir(parents=True, exist_ok=True)
            report = run_stage3(args, inputs, collision, options, plain, plain_info, config["stage2_ckpt"])
        else:
            scale = STAGE2["guidance_scale"] if args.baseline else config["guidance_scale"]
            guided, info = generate_guided(inputs, options, scale, baseline=args.baseline)
            report = measure_pair(inputs, collision, plain, guided, plain_info, info,
                                  sampling="Stage 0" if args.baseline else "Current", scene_seed=args.scene_seed)
            if args.trace_gradients:
                trace, shift = replay_gradients(inputs, options, guided, info, baseline=args.baseline)
                report.update(timesteps=trace, trace_replay_max_shift=shift,
                              obstacle_support_gradient_ratio=gradient_ratio(trace))
    finally:
        env.close()
    dump(output, report)
    print_summary(report, output)


if __name__ == "__main__":
    main()
