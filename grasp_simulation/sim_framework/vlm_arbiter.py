"""L3 high-level semantic arbiter: 448x448 SoM, 3D instance summaries, FastGate, VLM & Rule fallback."""
from __future__ import annotations

import os
from time import perf_counter

import numpy as np

from ._grasp_probe import deproject_pixels
from .contracts import (
    FrameworkConfig,
    InstanceSummary,
    ObservationFrame,
    PerceptionGraspFeedback,
    VLMDecision,
)

from real_nero_grasp.vlm_clear_decision import render_som_image as _render_som, request_clear_decision


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def _expand_bbox(bbox: tuple[int, int, int, int], width: int, height: int, ratio: float = 0.35) -> tuple[int, int, int, int]:
    bw = max(1, bbox[2] - bbox[0])
    bh = max(1, bbox[3] - bbox[1])
    dx = int(round(bw * ratio))
    dy = int(round(bh * ratio))
    return (
        max(0, bbox[0] - dx),
        max(0, bbox[1] - dy),
        min(width - 1, bbox[2] + dx),
        min(height - 1, bbox[3] + dy),
    )


def build_instance_summaries(
    env,
    frame: ObservationFrame,
    target_id: int,
    *,
    ignore_ids: set[int] | None = None,
) -> list[InstanceSummary]:
    """Compute compact 3D geometric summaries for all visible free objects on the tabletop."""
    ignore = set(ignore_ids or ())
    h, w = frame.depth_m.shape[:2]
    free_ids = {env.model.body(name).id: name for name in env.object_names}
    valid_depth = np.isfinite(frame.depth_m) & (frame.depth_m > 0.05) & (frame.depth_m < 3.0)

    # First locate target geometry in camera & base frames for relative depth_delta and expanded IoU.
    t_mask = (frame.seg_body_ids == int(target_id)) & valid_depth
    t_bbox = None
    t_depth_med = None
    if np.any(t_mask):
        tv, tu = np.nonzero(t_mask)
        t_bbox = (int(tu.min()), int(tv.min()), int(tu.max()), int(tv.max()))
        t_depth_med = float(np.median(frame.depth_m[tv, tu]))
    t_exp = _expand_bbox(t_bbox, w, h, ratio=0.45) if t_bbox is not None else None

    fx, fy = float(frame.K[0, 0]), float(frame.K[1, 1])
    cx, cy = float(frame.K[0, 2]), float(frame.K[1, 2])
    R_bc, t_bc = frame.T_base_camera[:3, :3], frame.T_base_camera[:3, 3]
    summaries: list[InstanceSummary] = []
    for body_id, body_name in sorted(free_ids.items()):
        if body_id in ignore:
            continue
        mask = (frame.seg_body_ids == body_id) & valid_depth
        count = int(np.count_nonzero(mask))
        if count < 12:
            continue
        vs, us = np.nonzero(mask)
        depths = frame.depth_m[vs, us].astype(float)
        cam_pts = np.column_stack(((us - cx) * depths / fx, (vs - cy) * depths / fy, depths))
        pts_base = cam_pts @ R_bc.T + t_bc
        bbox = (int(us.min()), int(vs.min()), int(us.max()), int(vs.max()))
        depth_med = float(np.median(depths))
        depth_delta = 0.0 if (t_depth_med is None or body_id == int(target_id)) else float(depth_med - t_depth_med)
        exp_iou = 1.0 if body_id == int(target_id) else (_bbox_iou(bbox, t_exp) if t_exp is not None else 0.0)
        label = getattr(env, "target_object", "target") if body_name == "target" else body_name
        summaries.append(
            InstanceSummary(
                instance_id=int(body_id),
                body_name=body_name,
                label=str(label),
                z_max_base=float(np.max(pts_base[:, 2])),
                z_min_base=float(np.min(pts_base[:, 2])),
                center_base=np.median(pts_base, axis=0).tolist(),
                depth_delta_m=depth_delta,
                expanded_iou=exp_iou,
                valid_points=count,
                bbox_xyxy=bbox,
            )
        )
    return summaries


def render_som_image(
    frame: ObservationFrame,
    summaries: list[InstanceSummary],
    target_id: int,
    *,
    size: int = 448,
) -> np.ndarray:
    """Render a 448x448 Set-of-Mark (SoM) RGB image: green TARGET + numbered obstacle IDs."""
    return _render_som(frame.rgb, [summary.to_dict() for summary in summaries], target_id, size=size)


class FastGate:
    """Zero-VLM fast path when target is clearly visible and unobstructed."""

    def __init__(self, *, xy_clearance_m: float = 0.085, iou_threshold: float = 0.02):
        self.xy_clearance_m = float(xy_clearance_m)
        self.iou_threshold = float(iou_threshold)

    def evaluate(
        self,
        summaries: list[InstanceSummary],
        target_id: int,
        *,
        cleared_ids: set[int],
        failed_ids: set[int],
        feedback: PerceptionGraspFeedback | None,
    ) -> VLMDecision | None:
        start = perf_counter()
        if feedback is not None or cleared_ids or failed_ids:
            return None
        target = next((s for s in summaries if s.instance_id == int(target_id)), None)
        if target is None or target.valid_points < 40:
            return None
        t_xy = np.asarray(target.center_base[:2], dtype=float)
        for item in summaries:
            if item.instance_id == int(target_id):
                continue
            xy_dist = float(np.linalg.norm(np.asarray(item.center_base[:2], dtype=float) - t_xy))
            if item.expanded_iou > self.iou_threshold or xy_dist < self.xy_clearance_m or item.depth_delta_m < -0.02:
                return None
        return VLMDecision(
            action="ATTEMPT_GRASP",
            candidate_queue=[],
            reason="fast_gate: clear isolated target",
            latency_s=perf_counter() - start,
            source="fast_gate",
        )


class VLMArbiter:
    """Unified L3 arbiter: OpenAI-compatible VLM API, local Qwen2.5-VL hook, and deterministic Rule fallback."""

    def __init__(
        self,
        config: FrameworkConfig,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_s: float = 8.0,
        qwen_local_model=None,
    ):
        self.config = config
        self.api_base = api_base or os.environ.get("VLM_API_BASE")
        self.api_key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or "EMPTY"
        self.model_name = model_name or os.environ.get("VLM_MODEL_NAME", "qwen2.5-vl-7b-instruct")
        self.timeout_s = float(timeout_s)
        self.qwen_local_model = qwen_local_model
        self._lora_enabled = False
        self.fast_gate = FastGate()

    def set_lora_enabled(self, enabled: bool) -> None:
        """Toggle LoRA on local Qwen2.5-VL: False for L3 decision, True for part-level segmentation."""
        self._lora_enabled = bool(enabled)
        if self.qwen_local_model is not None:
            setter = getattr(self.qwen_local_model, "set_adapter_enabled", None)
            if callable(setter):
                setter(self._lora_enabled)

    def _rule_decide(
        self,
        summaries: list[InstanceSummary],
        target_id: int,
        *,
        cleared_ids: set[int],
        failed_ids: set[int],
        feedback: PerceptionGraspFeedback | None,
    ) -> VLMDecision:
        start = perf_counter()
        target = next((s for s in summaries if s.instance_id == int(target_id)), None)
        obstacles = [
            s for s in summaries
            if s.instance_id != int(target_id) and s.instance_id not in cleared_ids and s.instance_id not in failed_ids
        ]

        if self.config.vlm_mode == "no_clear":
            if feedback is not None and feedback.status == "UNGRASPABLE":
                return VLMDecision("ABORT", [], "no_clear ablation: target ungraspable", perf_counter() - start, "rule")
            return VLMDecision("ATTEMPT_GRASP", [], "no_clear ablation: attempt direct grasp", perf_counter() - start, "rule")

        # Identify stacked / covering / directly blocking obstacles.
        def _is_top_stacked_on(upper: InstanceSummary, lower: InstanceSummary) -> bool:
            xy = float(np.linalg.norm(np.asarray(upper.center_base[:2]) - np.asarray(lower.center_base[:2])))
            return xy < 0.075 and upper.z_max_base > lower.z_max_base + 0.015

        # Case 1: L2 already returned OBSTACLE_BLOCKED or UNGRASPABLE feedback.
        if feedback is not None and feedback.status in ("UNGRASPABLE", "LOST"):
            if not obstacles:
                return VLMDecision("ABORT", [], "no remaining clearable obstacles", perf_counter() - start, "rule")
            blocker_set = set(feedback.blocking_instance_ids)
            by_id = {s.instance_id: s for s in obstacles}

            # Expand upward: if another obstacle sits on top of a blocker, it MUST be cleared first!
            def _priority_key(item: InstanceSummary):
                above_blocker = any(
                    _is_top_stacked_on(item, by_id[b]) for b in blocker_set if b in by_id and b != item.instance_id
                )
                is_blocker = item.instance_id in blocker_set
                block_weight = float(feedback.blocking_ratio.get(str(item.instance_id), 0.0))
                return (1 if above_blocker else 0, round(item.z_max_base, 3), 1 if is_blocker else 0, block_weight, item.expanded_iou)

            ranked = sorted(obstacles, key=_priority_key, reverse=True)
            queue = [s.instance_id for s in ranked]
            return VLMDecision(
                action="CLEAR_OBSTACLE",
                candidate_queue=queue,
                reason=f"rule: clear top/blocking obstacle {queue[0]} after {feedback.failure_reason}",
                latency_s=perf_counter() - start,
                source="rule",
            )

        # Case 2: Target completely occluded / lost in initial view -> clear highest obstacle first.
        if target is None:
            if not obstacles:
                return VLMDecision("ABORT", [], "target lost and no obstacles visible", perf_counter() - start, "rule")
            ranked = sorted(obstacles, key=lambda s: (s.z_max_base, s.valid_points), reverse=True)
            queue = [s.instance_id for s in ranked]
            return VLMDecision(
                action="CLEAR_OBSTACLE",
                candidate_queue=queue,
                reason=f"rule: target lost, clear topmost obstacle {queue[0]}",
                latency_s=perf_counter() - start,
                source="rule",
            )

        # Case 3: Target visible, check if any obstacle is physically stacked ON TOP of the target.
        stacked_above = [s for s in obstacles if _is_top_stacked_on(s, target)]
        if stacked_above:
            ranked = sorted(stacked_above, key=lambda s: s.z_max_base, reverse=True)
            # Also include any remaining overlapping obstacles in top-down order.
            rest = [s for s in sorted(obstacles, key=lambda x: x.z_max_base, reverse=True) if s not in ranked]
            queue = [s.instance_id for s in ranked + rest]
            return VLMDecision(
                action="CLEAR_OBSTACLE",
                candidate_queue=queue,
                reason=f"rule: stacked obstacle {queue[0]} sits above target",
                latency_s=perf_counter() - start,
                source="rule",
            )

        # Case 4: Side occlusion or clear target -> let L2 decide 0/1/2 side views vs OBSTACLE_BLOCKED.
        return VLMDecision(
            action="ATTEMPT_GRASP",
            candidate_queue=[],
            reason="rule: no top stack detected, delegate to L2 active perception",
            latency_s=perf_counter() - start,
            source="rule",
        )

    def _call_openai_vlm(
        self,
        som_rgb: np.ndarray,
        summaries: list[InstanceSummary],
        target_id: int,
        *,
        cleared_ids: set[int],
        failed_ids: set[int],
        feedback: PerceptionGraspFeedback | None,
    ) -> VLMDecision | None:
        if not self.api_base:
            return None
        start = perf_counter()
        payload_summary = {
            "target_id": int(target_id),
            "instances": [s.to_dict() for s in summaries],
            "cleared_ids": sorted(cleared_ids),
            "failed_ids": sorted(failed_ids),
            "feedback": feedback.to_dict() if feedback is not None else None,
        }
        try:
            action, ids, reason = request_clear_decision(
                som_rgb, payload_summary, api_base=self.api_base, api_key=self.api_key,
                model_name=self.model_name, timeout_s=self.timeout_s,
            )
            queue = [item for item in ids if item not in cleared_ids and item not in failed_ids]
            return VLMDecision(action=action, candidate_queue=queue, reason=reason,
                               latency_s=perf_counter() - start, source="vlm")
        except (OSError, KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
            print(f"[VLM fallback -> rule] {type(exc).__name__}: {exc}", flush=True)
            return None

    def decide(
        self,
        som_rgb: np.ndarray,
        summaries: list[InstanceSummary],
        target_id: int,
        *,
        cleared_ids: set[int],
        failed_ids: set[int],
        feedback: PerceptionGraspFeedback | None = None,
    ) -> VLMDecision:
        if self.config.fast_gate:
            fast = self.fast_gate.evaluate(
                summaries, target_id, cleared_ids=cleared_ids, failed_ids=failed_ids, feedback=feedback
            )
            if fast is not None:
                return fast

        if self.config.vlm_mode == "vlm":
            self.set_lora_enabled(False)
            vlm_decision = self._call_openai_vlm(
                som_rgb, summaries, target_id, cleared_ids=cleared_ids, failed_ids=failed_ids, feedback=feedback
            )
            if vlm_decision is not None:
                return vlm_decision

        return self._rule_decide(
            summaries, target_id, cleared_ids=cleared_ids, failed_ids=failed_ids, feedback=feedback
        )
