"""Top-level 3-layer closed-loop state machine (L3 Arbiter -> L2 ActiveBridge -> L1 UnifiedExecutor)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from sim_backend import SimSceneManager

from .active_bridge import ActivePerceptionBridge
from .contracts import FrameworkConfig, ObservationArchive, ObservationFrame, PerceptionGraspFeedback
from .executor import ExecutionResult, UnifiedExecutor, collision_blockers
from .generators import GraspGenXAdapterGenerator, GraspGenXGenerator, HeuristicAntipodalGenerator
from .vlm_arbiter import VLMArbiter, build_instance_summaries, render_som_image

_UNNECESSARY_CLEAR_SCENARIOS = {"S1_Light", "S2_Moderate_Blind", "single_clear"}
_CLEAR_TARGET_SHIFT_M = .015
_OBSERVATION_Q_ATOL_RAD = np.deg2rad(.5)


@dataclass
class EpisodeResult:
    scenario: str
    scene_seed: int
    target_object: str
    success: bool
    status: str
    total_side_views: int
    total_clear_rounds: int
    vlm_calls: int
    fast_gate_bypasses: int
    unnecessary_clear: bool
    cleared_objects: list[str]
    time_breakdown_s: dict[str, float]
    decision_log: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    vlm_api_calls: int = 0
    sampling_log: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _make_generator(config: FrameworkConfig, *, adapter_checkpoint=None, guidance_scale=None, residual_strength=None,
                    sampler_options=None):
    opts = dict(sampler_options or {})
    if config.generator == "heuristic":
        return HeuristicAntipodalGenerator()
    if config.generator == "graspgenx":
        if guidance_scale is not None:
            opts["guidance_scale"] = float(guidance_scale)
        return GraspGenXGenerator(**opts)
    if config.generator == "adapter":
        if residual_strength is not None:
            opts["strength"] = float(residual_strength)
        return GraspGenXAdapterGenerator(checkpoint=adapter_checkpoint, guidance_scale=guidance_scale, **opts)
    raise ValueError(f"Unknown generator: {config.generator}")


class ThreeLayerController:
    """Orchestrates L3 (VLM/Rule) + L2 (Adaptive Multi-View) + L1 (Unified Grasp & Clear)."""

    def __init__(
        self,
        env,
        config: FrameworkConfig | None = None,
        *,
        arbiter: VLMArbiter | None = None,
        save_som_dir: Path | None = None,
        camera_mode: str = "clean",
        noise_seed: int = 0,
        adapter_checkpoint: Path | None = None,
        guidance_scale: float | None = None,
        residual_strength: float | None = None,
        sampler_options: dict | None = None,
        vlm_config: dict | None = None,
        debug_viz_dir: Path | None = None,
    ):
        self.env = env
        self.config = FrameworkConfig() if config is None else config
        self.archive = ObservationArchive.for_scene(env, max_frames=self.config.max_archive_frames)
        # ThreeLayerController manages archive reuse/reset via _verify_after_clear.
        self.executor = UnifiedExecutor(env, config=self.config)
        self.generator = _make_generator(
            self.config,
            adapter_checkpoint=adapter_checkpoint,
            guidance_scale=guidance_scale,
            residual_strength=residual_strength,
            sampler_options=sampler_options,
        )
        self.target_id = int(env.model.body("target").id)
        self.camera_mode = camera_mode
        self.noise_seed = int(noise_seed)
        self.save_som_dir = Path(save_som_dir) if save_som_dir is not None else None
        if self.save_som_dir is not None:
            self.save_som_dir.mkdir(parents=True, exist_ok=True)
        if arbiter is not None:
            self.arbiter = arbiter
        elif vlm_config:
            self.arbiter = VLMArbiter(
                self.config,
                api_base=vlm_config.get("api_base") or None,
                api_key=vlm_config.get("api_key") or None,
                model_name=vlm_config.get("model_name") or None,
                timeout_s=float(vlm_config.get("timeout_s", 15.0)),
            )
        else:
            self.arbiter = VLMArbiter(self.config)
        self.debug_viz = None
        self.debug_grasp_index = 0
        if debug_viz_dir is not None:
            from sim_pipeline.visualizer import TrialVisualizer
            self.debug_viz = TrialVisualizer(debug_viz_dir, interactive=env.viewer is not None)
        self.bridge = ActivePerceptionBridge(
            env,
            self.archive,
            config=self.config,
            generator=self.generator,
            camera_mode=self.camera_mode, noise_seed=self.noise_seed,
            target_instance_id=self.target_id,
            executor=self.executor,
            debug_log=self._debug_log if self.debug_viz is not None else None,
        )

    @staticmethod
    def _debug_log(event, data):
        if not isinstance(data, dict):
            print(f"[{event}] {data}", flush=True)
            return
        if event == "L3 3D summaries":
            objs = ", ".join(
                f"{i['instance_id']}:{i['body_name']}(z={i['z_max_base']*1000:.0f}mm,n={i['valid_points']})"
                for i in data.get("instances", [])
            )
            print(f"[L3 step={data.get('step')}] 可见物体: {objs}", flush=True)
            return
        if event == "L3 L2 feedback":
            if data is None:
                return
            print(f"[L3<-L2] id={data.get('object_id')} status={data.get('status')} "
                  f"reason={data.get('failure_reason')} views={data.get('used_side_views')} "
                  f"blockers={data.get('blocking_instance_ids')}", flush=True)
            return
        if event == "L3 decision":
            print(f"[L3 决策] source={data.get('source')} ({data.get('latency_s') or 0:.2f}s) "
                  f"action={data.get('action')} queue={data.get('candidate_queue')}", flush=True)
            return
        if event == "L2 L0/L1/L2 probes":
            counts = {}
            for c in data.get("candidates", []):
                k = c.get("outcome", "other")
                counts[k] = counts.get(k, 0) + 1
            summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(f"[L2 探针] id={data.get('instance_id')} ({data.get('candidate_count')}个: {summary}) "
                  f"Occ={(data.get('Occupied') or 0) * 100:.1f}% Unk={(data.get('Unknown') or 0) * 100:.1f}% "
                  f"blockers={data.get('blocking_instance_ids')} -> pick={data.get('selected_id')}", flush=True)
            return
        if event == "L2 center move":
            c = data.get("center", [0, 0, 0])
            print(f"[L2 中心视角] {data.get('view_label')} target=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f})", flush=True)
            return
        if event == "L2 center skipped":
            print(f"[L2 中心视角跳过] {data.get('view_label')} reason={data.get('rejection')}", flush=True)
            return
        if event in ("L2 NBV move", "L2 NBV exposure"):
            extra = f" novel={data['novel_source_ratio']:.2f} regen={data.get('regenerated')}" if "novel_source_ratio" in data else ""
            print(f"[{event}] {data.get('view_label')} az={data.get('azimuth_deg') or 0:.0f}° "
                  f"tilt={data.get('tilt_deg') or 0:.0f}° gain={data['expected_entropy_drop_bits']:.2f} bits{extra}",
                  flush=True)
            return
        if event == "L2 stop":
            print(f"[L2 结束] reason={data.get('reason')} side_views={data.get('side_views_used')}/{data.get('side_view_budget')}", flush=True)
            return
        if event == "L1 selection":
            sel = data.get("selected")
            if sel:
                print(f"[L1 选姿] body={data.get('body')} pick={sel.get('candidate_id')} score={sel.get('score') or 0:.3f}", flush=True)
            else:
                print(f"[L1 选姿] body={data.get('body')} pick=None", flush=True)
            return
        if event == "L1 execution":
            ok = data.get("success")
            if ok:
                print(f"[L1 执行] body={data.get('body_name')} ({data.get('mode')}) cand={data.get('candidate_id')} "
                      f"SUCCESS lift={(data.get('lift_dz_m') or 0) * 1000:.1f}mm", flush=True)
            else:
                print(f"[L1 执行] body={data.get('body_name')} ({data.get('mode')}) cand={data.get('candidate_id')} "
                      f"FAIL stage={data.get('failure_stage')} reason={data.get('failure_reason')}", flush=True)
            return
        print(f"[{event}] {json.dumps(data, ensure_ascii=False, allow_nan=False)}", flush=True)

    def _debug_grasps(self, body_name, selected):
        title = f"{body_name} | {selected.candidate_id} | solid = selected" if selected else f"{body_name} | no executable grasp"
        self.debug_grasp_index += 1
        self._debug_log("L1 selection", dict(body=body_name, selected=selected.to_dict() if selected else None))
        self.debug_viz.grasp_overlay(f"grasp_{self.debug_grasp_index:02d}", title, self.bridge.last_observation,
                                    [("Candidates", [.12, .82, .30], self.bridge.last_candidates, selected)],
                                    plane=self.env.table_plane_base)

    def _capture_initial_frame(self, label: str, times: dict[str, float]) -> ObservationFrame:
        t0 = perf_counter()
        self.bridge._capture(label)
        times["perception"] += perf_counter() - t0
        return self.archive.frames[-1]

    def _merge_bridge_times(self, times: dict[str, float], fb: PerceptionGraspFeedback) -> None:
        for k, v in fb.time_breakdown_s.items():
            times[k] = times.get(k, 0.0) + float(v)

    def _execute_candidates(self, body_name: str, mode: str, clear_slot_index: int, times: dict[str, float],
                            *, cleared_ids: set[int]) -> tuple[ExecutionResult | None, list[int]]:
        t0 = perf_counter()
        result = None
        preflight_blocker_ids = []
        excluded_ids = cleared_ids | {self.target_id}
        for cand in self.bridge.last_admitted_candidates:
            options = {}
            if self.debug_viz is not None:
                options["before_motion"] = lambda selected: self._debug_grasps(body_name, selected)
            result = self.executor.execute_pick(body_name, cand, mode=mode, clear_slot_index=clear_slot_index, **options)
            if self.debug_viz is not None:
                self._debug_log("L1 execution", asdict(result))
            if result.failure_stage in ("preflight", "lift_preflight", "retreat_preflight"):
                for instance_id in collision_blockers(self.env, result.failure_reason):
                    if instance_id not in excluded_ids and instance_id not in preflight_blocker_ids:
                        preflight_blocker_ids.append(instance_id)
            if result.preflight_passed:
                break
        if self.debug_viz is not None and (result is None or not result.preflight_passed):
            self._debug_grasps(body_name, None)
        times["execution"] += perf_counter() - t0
        return result, preflight_blocker_ids

    def _recover_observation(self, body_name: str, times: dict[str, float], log_entry: dict) -> bool:
        t0 = perf_counter()
        try:
            self.executor.retract_to_observation(body_name)
        except RuntimeError as error:
            log_entry["retract_failure_reason"] = str(error)
            return False
        finally:
            times["execution"] += perf_counter() - t0
        return True

    def _target_centroid(self, frame: ObservationFrame | None) -> np.ndarray | None:
        if frame is None:
            return None
        z = frame.depth_m
        mask = (frame.seg_body_ids == self.target_id) & np.isfinite(z) & (z > .05) & (z < 3.)
        v, u = np.nonzero(mask)
        if not len(v):
            return None
        d = z[v, u].astype(np.float64, copy=False)
        K = frame.K
        xyz_cam = np.column_stack((
            (u - K[0, 2]) * d / K[0, 0],
            (v - K[1, 2]) * d / K[1, 1],
            d,
        ))
        T = frame.T_base_camera
        centroid = T[:3, :3] @ xyz_cam.mean(axis=0) + T[:3, 3]
        return centroid if np.isfinite(centroid).all() else None

    def _ensure_observation(self, body_name: str, times: dict[str, float], log_entry: dict) -> bool:
        q_obs = getattr(self.executor, "observation_q", None)
        if not isinstance(q_obs, np.ndarray) or q_obs.shape != (7,) or not np.isfinite(q_obs).all():
            return True
        arm = getattr(self.bridge, "arm", None)
        if arm is None or not callable(getattr(arm, "get_joint_angles", None)):
            return True

        def at_observation() -> bool:
            current = np.asarray(arm.get_joint_angles(), dtype=float)
            return bool(
                current.shape == (7,)
                and np.isfinite(current).all()
                and np.allclose(current, q_obs, rtol=0., atol=_OBSERVATION_Q_ATOL_RAD)
            )

        if at_observation():
            return True
        if not self._recover_observation(body_name, times, log_entry):
            return False
        if not at_observation():
            log_entry["retract_failure_reason"] = "observation_pose_not_reached"
            return False
        return True

    def _verify_after_clear(
        self,
        obs_id: int,
        reference_frame: ObservationFrame | None,
        step: int,
        times: dict[str, float],
        log_entry: dict,
    ) -> ObservationFrame | None:
        before = self._target_centroid(reference_frame)
        if before is None:
            self.archive.clear()
            log_entry["clear_verification"] = dict(
                view_label=None,
                target_visible_before=False,
                target_visible_after=None,
                target_shift_m=None,
                archive_reused=False,
                archive_frame_count=len(self.archive.frames),
                ignored_body_ids=sorted(self.archive.ignored_body_ids),
            )
            return None

        label = f"verify_r{step}"
        existing = {frame.view_label for frame in self.archive.frames}
        suffix = 0
        while label in existing:
            suffix += 1
            label = f"verify_r{step}_{suffix}"

        verification = self._capture_initial_frame(label, times)
        after = self._target_centroid(verification)
        shift = float(np.linalg.norm(after - before)) if after is not None else None
        reuse = shift is not None and np.isfinite(shift) and shift <= _CLEAR_TARGET_SHIFT_M
        if reuse:
            self.archive.ignore_body_ids([int(obs_id)])
        else:
            self.archive.clear()
            self.archive.add_frame(verification)

        log_entry["clear_verification"] = dict(
            view_label=label,
            target_visible_before=True,
            target_visible_after=after is not None,
            target_shift_m=shift,
            archive_reused=bool(reuse),
            archive_frame_count=len(self.archive.frames),
            ignored_body_ids=sorted(self.archive.ignored_body_ids),
        )
        return verification

    def run_episode(self, scenario: str = "S1_Light", scene_seed: int = 0) -> EpisodeResult:
        wall_start = perf_counter()
        if isinstance(self.generator, GraspGenXGenerator):
            self.generator.sampling_log.clear()
        times = {
            "perception": 0.0,
            "vlm": 0.0,
            "probe": 0.0,
            "nbv_select": 0.0,
            "side_motion": 0.0,
            "generation": 0.0,
            "execution": 0.0,
        }
        cleared_ids: set[int] = set()
        cleared_names: list[str] = []
        failed_ids: set[int] = set()
        clear_slip_retries: dict[int, int] = {}
        target_slip_retries = 0
        decision_log: list[dict] = []
        feedback: PerceptionGraspFeedback | None = None
        total_side_views = 0
        total_clear_rounds = 0
        vlm_calls = 0
        vlm_api_calls = 0
        fast_gate_bypasses = 0
        status = "ABORTED"
        success = False
        max_steps = 2 * self.config.clear_max_rounds + 3
        observation_reference: ObservationFrame | None = None

        for step in range(max_steps):
            if not self.archive.frames:
                observation_reference = self._capture_initial_frame(f"center_r{step}", times)
            if observation_reference is None:
                observation_reference = self.archive.frames[0]
            latest_frame = self.archive.frames[-1]
            summaries = build_instance_summaries(self.env, latest_frame, self.target_id, ignore_ids=cleared_ids)
            som_rgb = render_som_image(latest_frame, summaries, self.target_id, size=448)
            if self.save_som_dir is not None:
                cv2.imwrite(str(self.save_som_dir / f"step_{step:02d}_som.png"), cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR))
            if self.debug_viz is not None:
                som_path = self.debug_viz.save_image(f"step_{step:02d}_som", cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR))
                self._debug_log("L3 3D summaries", dict(step=step, instances=[row.to_dict() for row in summaries]))
                self._debug_log("L3 L2 feedback", feedback.to_dict() if feedback is not None else None)

            decision = self.arbiter.decide(
                som_rgb, summaries, self.target_id,
                cleared_ids=cleared_ids, failed_ids=failed_ids, feedback=feedback,
            )
            times["vlm"] += float(decision.latency_s)
            if self.debug_viz is not None:
                self._debug_log("L3 decision", decision.to_dict())
                if self.debug_viz.interactive:
                    self.debug_viz.worker("photo", som_path)
            if decision.source == "fast_gate":
                fast_gate_bypasses += 1
            else:
                vlm_calls += 1
                vlm_api_calls += int(decision.source == "vlm")

            log_entry = {
                "step": step,
                "decision": decision.to_dict(),
                "cleared_ids": sorted(cleared_ids),
                "failed_ids": sorted(failed_ids),
            }

            if decision.action == "ABORT":
                decision_log.append(log_entry)
                status = "ABORTED"
                break

            if decision.action == "ATTEMPT_GRASP":
                fb, cand = self.bridge.acquire_and_select(
                    self.target_id,
                    max_side_views=self.config.max_side_views_target,
                    generator=self.generator,
                    nbv_mode=self.config.nbv_mode,
                    ignore_blocker_ids=cleared_ids,
                )
                self._merge_bridge_times(times, fb)
                total_side_views += int(fb.used_side_views)
                log_entry["feedback"] = fb.to_dict()
                if self.debug_viz is not None:
                    log_entry["l2_trace"] = self.bridge.last_trace
                if fb.status == "GRASPABLE" and cand is not None:
                    exec_res, preflight_blocker_ids = self._execute_candidates(
                        "target", "target", 0, times, cleared_ids=cleared_ids)
                    log_entry["execution"] = asdict(exec_res) if exec_res is not None else None
                    decision_log.append(log_entry)
                    if exec_res is not None and exec_res.Y_phys:
                        success = True
                        status = "SUCCESS"
                        break
                    probe_ratios = fb.blocking_ratio if isinstance(fb.blocking_ratio, dict) else {}
                    probe_ratios = probe_ratios or getattr(self.bridge, "last_blocking_ratio", {})
                    if not probe_ratios and fb.blocking_instance_ids:
                        ratio = fb.blocking_ratio if isinstance(fb.blocking_ratio, float) else 0.0
                        probe_ratios = dict.fromkeys(map(str, fb.blocking_instance_ids), ratio)
                    blocking_ratio = {str(i): probe_ratios.get(str(i), 1.0) for i in preflight_blocker_ids}
                    excluded_ids = cleared_ids | {self.target_id}
                    blocking_ratio.update((i, ratio) for i, ratio in probe_ratios.items()
                                          if int(i) not in excluded_ids)
                    if exec_res is not None and exec_res.execution_started:
                        self.archive.clear()
                        observation_reference = None
                        if step + 1 < max_steps and not self._recover_observation("target", times, log_entry):
                            status = "RETRACT_FAILED"
                            break
                        if exec_res.preflight_passed and exec_res.failure_reason in (
                            "missing_payload_contact", "lost_payload_during_lift", "unstable_hardware_hold",
                        ):
                            # Rejected candidates cannot explain a different grasp losing its payload.
                            log_entry["prior_candidate_blockers"] = sorted(map(int, blocking_ratio))
                            blocking_ratio = {}
                            preflight_blocker_ids = []
                        if not preflight_blocker_ids and not blocking_ratio and target_slip_retries < 1:
                            target_slip_retries += 1
                            log_entry["target_slip_retry"] = target_slip_retries
                            feedback = None
                            continue
                    feedback = PerceptionGraspFeedback(
                        object_id=self.target_id,
                        status="UNGRASPABLE",
                        perception_sufficient=True,
                        used_side_views=fb.used_side_views,
                        failure_reason="EXECUTION_FAILED",
                        blocking_instance_ids=list(map(int, blocking_ratio)),
                        blocking_ratio=blocking_ratio,
                        time_breakdown_s=fb.time_breakdown_s,
                    )
                else:
                    if self.debug_viz is not None:
                        self._debug_grasps("target", None)
                    feedback = fb
                    decision_log.append(log_entry)
                continue

            if decision.action == "CLEAR_OBSTACLE":
                if total_clear_rounds >= self.config.clear_max_rounds:
                    log_entry["note"] = "clear_max_rounds_reached"
                    decision_log.append(log_entry)
                    status = "MAX_CLEAR_ROUNDS"
                    break
                reobserve = False
                clear_verified = False
                for obs_id in decision.candidate_queue:
                    if obs_id in cleared_ids or obs_id in failed_ids or obs_id == self.target_id:
                        continue
                    obs_name = self.env.model.body(int(obs_id)).name
                    fb_o, cand_o = self.bridge.acquire_and_select(
                        int(obs_id),
                        max_side_views=self.config.max_side_views_obstacle,
                        generator=self.generator,
                        nbv_mode=self.config.nbv_mode,
                        ignore_blocker_ids=cleared_ids,
                        clear_slot_index=total_clear_rounds,
                    )
                    self._merge_bridge_times(times, fb_o)
                    total_side_views += int(fb_o.used_side_views)
                    attempt = None
                    if self.debug_viz is not None:
                        attempt = dict(body=obs_name, feedback=fb_o.to_dict(), l2_trace=self.bridge.last_trace)
                        log_entry.setdefault("obstacle_attempts", []).append(attempt)
                    if fb_o.status == "GRASPABLE" and cand_o is not None:
                        exec_o, _ = self._execute_candidates(
                            obs_name, "clear_obstacle", total_clear_rounds, times, cleared_ids=cleared_ids)
                        if attempt is not None:
                            attempt["execution"] = asdict(exec_o) if exec_o is not None else None
                        if exec_o is not None and exec_o.success:
                            cleared_ids.add(int(obs_id))
                            cleared_names.append(obs_name)
                            total_clear_rounds += 1
                            log_entry["cleared_obstacle"] = {"id": int(obs_id), "name": obs_name, "slot": total_clear_rounds - 1}
                            if not self._ensure_observation(obs_name, times, log_entry):
                                self.archive.clear()
                                observation_reference = None
                                status = "RETRACT_FAILED"
                                break
                            observation_reference = self._verify_after_clear(
                                int(obs_id), observation_reference, step, times, log_entry,
                            )
                            clear_verified = True
                            reobserve = True
                            break
                        slip_retries = clear_slip_retries.get(obs_id, 0)
                        if exec_o is not None and exec_o.execution_started and slip_retries < 1:
                            if step + 1 < max_steps and not self._recover_observation(obs_name, times, log_entry):
                                status = "RETRACT_FAILED"
                                break
                            clear_slip_retries[obs_id] = slip_retries + 1
                            reobserve = True
                            break
                    elif self.debug_viz is not None:
                        self._debug_grasps(obs_name, None)
                    failed_ids.add(int(obs_id))
                decision_log.append(log_entry)
                if status == "RETRACT_FAILED":
                    break
                if not reobserve:
                    status = "CLEAR_FAILED"
                    break
                if not clear_verified:
                    # Scene geometry changed without verified reuse (e.g. slip retry).
                    self.archive.clear()
                    observation_reference = None
                feedback = None

        times["total_wall"] = perf_counter() - wall_start
        unnecessary_clear = (scenario in _UNNECESSARY_CLEAR_SCENARIOS) and (total_clear_rounds > 0)
        return EpisodeResult(
            scenario=scenario,
            scene_seed=int(scene_seed),
            target_object=str(getattr(self.env, "target_object", "box")),
            success=success,
            status=status,
            total_side_views=total_side_views,
            total_clear_rounds=total_clear_rounds,
            vlm_calls=vlm_calls,
            vlm_api_calls=vlm_api_calls,
            fast_gate_bypasses=fast_gate_bypasses,
            unnecessary_clear=unnecessary_clear,
            cleared_objects=cleared_names,
            time_breakdown_s={k: round(v, 4) for k, v in times.items()},
            decision_log=decision_log,
            config=self.config.to_dict(),
            sampling_log=list(self.generator.sampling_log) if isinstance(self.generator, GraspGenXGenerator) else [],
        )


def run_three_layer_episode(
    scenario: str = "S1_Light",
    scene_seed: int = 0,
    *,
    target_object: str = "red_cube",
    table: str = "tilted",
    config: FrameworkConfig | None = None,
    viewer: bool = False,
    keep_open: bool = False,
    save_som_dir: Path | None = None,
    camera_mode: str = "clean",
    layout: Path | None = None,
    adapter_checkpoint: Path | None = None,
    guidance_scale: float | None = None,
    residual_strength: float | None = None,
    sampler_options: dict | None = None,
    vlm_config: dict | None = None,
    debug_viz_dir: Path | None = None,
) -> EpisodeResult:
    if layout is not None:
        from .layout_loader import load_layout
        env = load_layout(layout, scene_seed=scene_seed, viewer=viewer)
    else:
        env = SimSceneManager().build(scenario, scene_seed, table=table, viewer=viewer, target_object=target_object)
    try:
        env.advance(1.2)
        controller = ThreeLayerController(
            env, config=config, save_som_dir=save_som_dir, camera_mode=camera_mode, noise_seed=scene_seed,
            adapter_checkpoint=adapter_checkpoint, guidance_scale=guidance_scale,
            residual_strength=residual_strength, sampler_options=sampler_options,
            vlm_config=vlm_config, debug_viz_dir=debug_viz_dir,
        )
        res = controller.run_episode(scenario=scenario, scene_seed=scene_seed)
        if viewer and keep_open and env.viewer is not None:
            print(f"[完成] {scenario} status={res.status} success={res.success}，关闭 MuJoCo 窗口即可退出...", flush=True)
            while env.viewer.is_running():
                env.viewer.sync()
                sleep(0.05)
        return res
    finally:
        env.close()
