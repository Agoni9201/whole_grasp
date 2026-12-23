"""L3 high-level semantic arbiter: 448x448 SoM, 3D instance summaries, FastGate, VLM & Rule fallback."""
from __future__ import annotations

import base64
import json
import os
from time import perf_counter
import urllib.error
import urllib.request

import cv2
import numpy as np

from ._grasp_probe import deproject_pixels
from .contracts import (
    FrameworkConfig,
    InstanceSummary,
    ObservationFrame,
    PerceptionGraspFeedback,
    VLMDecision,
)

_PALETTE_BGR = (
    (255, 165, 20),
    (50, 120, 255),
    (220, 60, 220),
    (255, 220, 40),
    (40, 200, 180),
    (120, 100, 255),
)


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
    h, w = frame.rgb.shape[:2]
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    sx, sy = size / float(w), size / float(h)
    canvas = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)

    markers = []
    for idx, item in enumerate(summaries):
        x1, y1, x2, y2 = item.bbox_xyxy
        rx1, ry1 = int(round(x1 * sx)), int(round(y1 * sy))
        rx2, ry2 = int(round(x2 * sx)), int(round(y2 * sy))
        is_target = item.instance_id == int(target_id)
        color = (40, 220, 50) if is_target else _PALETTE_BGR[idx % len(_PALETTE_BGR)]
        tag = f"TARGET ID={item.instance_id}" if is_target else f"ID={item.instance_id}"
        markers.append((is_target, rx1, ry1, rx2, ry2, color, tag))
    for _, x1, y1, x2, y2, color, _ in sorted(markers):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    occupied = []
    for _, rx1, ry1, _, _, color, tag in sorted(markers, key=lambda marker: not marker[0]):
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        height = th + 6
        left = min(rx1, max(0, size - tw - 8))
        right = left + tw + 8
        ideal = max(height, ry1)
        possible = sorted(range(height, size, height + 3), key=lambda y: abs(ideal - y))
        bottom = next((y for y in [ideal, *possible] if
                       all(right < a or left > c or y < b or y - height > d for a, b, c, d in occupied)), ideal)
        occupied.append((left, bottom - height, right, bottom))
        if abs(bottom - ideal) > 3:
            cv2.line(canvas, (left, bottom), (rx1, ry1), color, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, bottom - height), (right, bottom), color, -1)
        cv2.putText(canvas, tag, (left + 4, bottom - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _is_top_stacked_on(upper: InstanceSummary, lower: InstanceSummary) -> bool:
    xy = float(np.linalg.norm(np.asarray(upper.center_base[:2], dtype=float) - np.asarray(lower.center_base[:2], dtype=float)))
    # A tall neighbour observed down to the tabletop can have a higher top
    # without resting on this object. Allow a small depth/tilt tolerance.
    return (xy < 0.075 and upper.z_max_base > lower.z_max_base + 0.015
            and upper.z_min_base >= lower.z_max_base - 0.015)


class FastGate:
    """Zero-VLM fast path: let L1 probe first whenever target is visible with no top-stacked obstacle."""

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
        if feedback is not None:
            return None
        target = next((s for s in summaries if s.instance_id == int(target_id)), None)
        if target is None or target.valid_points < 40:
            return None
        for item in summaries:
            if item.instance_id == int(target_id) or item.instance_id in cleared_ids:
                continue
            if _is_top_stacked_on(item, target):
                return None
        return VLMDecision(
            action="ATTEMPT_GRASP",
            candidate_queue=[],
            reason="fast_gate: target visible with no top stack, probe L1 first",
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
            if feedback is not None and feedback.status in ("LOST", "UNGRASPABLE"):
                return VLMDecision("ABORT", [], f"no_clear ablation: {feedback.status}", perf_counter() - start, "rule")
            # The rule policy would clear here. Do not send an unlocalized
            # target to the direct-grasp branch when clearing is disabled.
            if target is None and obstacles:
                return VLMDecision("ABORT", [], "no_clear ablation: no target summary among visible obstacles",
                                   perf_counter() - start, "rule")
            return VLMDecision("ATTEMPT_GRASP", [], "no_clear ablation: attempt direct grasp", perf_counter() - start, "rule")

        by_id = {s.instance_id: s for s in obstacles}

        def _expand_blocking_chain(seed_ids: set[int]) -> set[int]:
            chain = {i for i in seed_ids if i in by_id}
            changed = True
            while changed:
                changed = False
                for item in obstacles:
                    if item.instance_id in chain:
                        continue
                    if any(_is_top_stacked_on(item, by_id[b]) for b in chain):
                        chain.add(item.instance_id)
                        changed = True
            return chain

        stacked_on_target = [s for s in obstacles if target is not None and _is_top_stacked_on(s, target)]

        # Case 1: L2 already returned UNGRASPABLE or LOST feedback.
        if feedback is not None and feedback.status in ("UNGRASPABLE", "LOST"):
            if not obstacles:
                return VLMDecision("ABORT", [], "no remaining clearable obstacles", perf_counter() - start, "rule")
            blocker_set = set(feedback.blocking_instance_ids)
            has_explicit_block = (
                bool(blocker_set)
                or feedback.failure_reason == "OBSTACLE_BLOCKED"
                or bool(stacked_on_target)
            )
            if (feedback.status == "UNGRASPABLE"
                    and feedback.failure_reason in ("IK_UNREACHABLE", "TABLE_CLEARANCE", "PREFLIGHT_FAILED")
                    and not has_explicit_block):
                return VLMDecision(
                    action="ABORT",
                    candidate_queue=[],
                    reason=f"rule: non-obstacle failure ({feedback.failure_reason}), avoid blind clear",
                    latency_s=perf_counter() - start,
                    source="rule",
                )

            chain_ids = _expand_blocking_chain(blocker_set | {s.instance_id for s in stacked_on_target})
            if chain_ids:
                candidates = [by_id[i] for i in chain_ids]
            elif feedback.status == "LOST" or target is None:
                candidates = obstacles
            elif feedback.failure_reason in ("INSUFFICIENT_EVIDENCE", "NO_SAFE_SIDE_VIEW", "SIDE_MOTION_FAILED"):
                candidates = [s for s in obstacles if s.expanded_iou > 0.0]
            else:
                candidates = []

            if not candidates:
                return VLMDecision(
                    action="ABORT",
                    candidate_queue=[],
                    reason=f"rule: no clearable blocking obstacle after {feedback.failure_reason}",
                    latency_s=perf_counter() - start,
                    source="rule",
                )

            ratios = feedback.blocking_ratio if isinstance(feedback.blocking_ratio, dict) else {}

            def _priority_key(item: InstanceSummary):
                above_blocker = any(
                    _is_top_stacked_on(item, by_id[b]) for b in blocker_set if b in by_id and b != item.instance_id
                )
                above_target = target is not None and _is_top_stacked_on(item, target)
                is_blocker = item.instance_id in blocker_set
                block_weight = float(ratios.get(str(item.instance_id), 0.0))
                return (
                    1 if (above_blocker or above_target) else 0,
                    round(item.z_max_base, 3),
                    1 if is_blocker else 0,
                    block_weight,
                    item.expanded_iou,
                )

            ranked = sorted(candidates, key=_priority_key, reverse=True)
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
        if stacked_on_target:
            chain_ids = _expand_blocking_chain({s.instance_id for s in stacked_on_target})
            ranked = sorted((by_id[i] for i in chain_ids), key=lambda s: s.z_max_base, reverse=True)
            queue = [s.instance_id for s in ranked]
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
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload_summary = {
            "target_id": int(target_id),
            "instances": [s.to_dict() for s in summaries],
            "cleared_ids": sorted(cleared_ids),
            "failed_ids": sorted(failed_ids),
            "feedback": feedback.to_dict() if feedback is not None else None,
        }
        prompt = (
            "You are a robotic manipulation arbiter (L3). Output ONLY compact JSON with keys "
            '{"action":"ATTEMPT_GRASP"|"CLEAR_OBSTACLE"|"ABORT","candidate_queue":[int,...]}. '
            "Rules: (1) Never predict 3D coordinates. "
            "(2) Output CLEAR_OBSTACLE ONLY if: an obstacle is stacked directly ON TOP of target (nearby XY and higher z_max_base), "
            "OR target is missing from instances, OR feedback reports OBSTACLE_BLOCKED / non-empty blocking_instance_ids. "
            "If feedback reports IK_UNREACHABLE, TABLE_CLEARANCE, or PREFLIGHT_FAILED with empty blocking_instance_ids and no obstacle stacked on target, output ABORT instead of blind clearing. "
            "(3) If target is visible with obstacles only BESIDE it (not stacked on top) and feedback is null, "
            "output ATTEMPT_GRASP with candidate_queue=[] so L2 active multi-view handles side occlusion first. "
            "(4) For CLEAR_OBSTACLE, include only obstacles that genuinely block the target: "
            "those stacked directly on top of the target, listed in feedback.blocking_instance_ids, "
            "or immediately obstructing the target's grasp space. Do not include distant or unrelated obstacles. "
            "Order candidate_queue from topmost (highest z_max_base) to lowest.\n"
            f"State: {json.dumps(payload_summary, ensure_ascii=False)}"
        )
        body = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": 64,
            "enable_thinking": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            self.api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            start_idx = text.find("{")
            end_idx = text.rfind("}")
            parsed = json.loads(text[start_idx : end_idx + 1])
            action = str(parsed["action"])
            if action not in ("ATTEMPT_GRASP", "CLEAR_OBSTACLE", "ABORT"):
                raise ValueError(f"Unsupported VLM action: {action!r}")
            queue = [int(x) for x in parsed.get("candidate_queue", []) if int(x) not in cleared_ids and int(x) not in failed_ids]
            return VLMDecision(action=action, candidate_queue=queue, reason=str(parsed.get("reason", "vlm")),
                               latency_s=perf_counter() - start, source="vlm")
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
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
        if feedback is not None and feedback.failure_reason in ("PREFLIGHT_BUDGET_EXHAUSTED", "VIEW_MOTION_VETO"):
            # Neither a search limit nor a simulator veto is visual evidence for clearing.
            return VLMDecision("ABORT", [], f"rule: {feedback.failure_reason}", 0., "rule")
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
