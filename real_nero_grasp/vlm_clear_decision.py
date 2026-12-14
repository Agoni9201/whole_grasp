"""Set-of-mark rendering and VLM decision protocol shared by simulation and hardware."""

import base64
import json
from time import perf_counter
from urllib.parse import urlsplit
import urllib.request

import cv2
import numpy as np


_PALETTE_BGR = (
    (255, 165, 20),
    (50, 120, 255),
    (220, 60, 220),
    (255, 220, 40),
    (40, 200, 180),
    (120, 100, 255),
)


def render_som_image(
    rgb: np.ndarray,
    summaries: list[dict],
    target_id: int,
    *,
    size: int = 448,
) -> np.ndarray:
    """Render a 448x448 Set-of-Mark (SoM) RGB image: green TARGET + numbered obstacle IDs."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sx, sy = size / float(w), size / float(h)
    canvas = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)

    markers = []
    for idx, item in enumerate(summaries):
        x1, y1, x2, y2 = item["bbox_xyxy"]
        rx1, ry1 = int(round(x1 * sx)), int(round(y1 * sy))
        rx2, ry2 = int(round(x2 * sx)), int(round(y2 * sy))
        instance_id = item["instance_id"]
        is_target = instance_id == int(target_id)
        color = (40, 220, 50) if is_target else _PALETTE_BGR[idx % len(_PALETTE_BGR)]
        tag = f"TARGET ID={instance_id}" if is_target else f"ID={instance_id}"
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


def request_clear_decision(som_rgb, payload_summary, *, api_base, api_key, model_name, timeout_s):
    """Request a semantic action and an ordered list of frame-local candidate IDs."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the marked RGB image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    prompt = (
        "You are a robotic manipulation arbiter (L3). Output ONLY compact JSON with keys "
        '{"action":"ATTEMPT_GRASP"|"CLEAR_OBSTACLE"|"ABORT","candidate_queue":[int,...]}. '
        "Rules: (1) Never predict 3D coordinates. "
        "(2) Output CLEAR_OBSTACLE ONLY if: an obstacle is stacked directly ON TOP of target (nearby XY and higher z_max_base), "
        "OR target is missing from instances, OR feedback reports UNGRASPABLE/OBSTACLE_BLOCKED. "
        "(3) If target is visible with obstacles only BESIDE it (not stacked on top) and feedback is null, "
        "output ATTEMPT_GRASP with candidate_queue=[] so L2 active multi-view handles side occlusion first. "
        "(4) For CLEAR_OBSTACLE, include only obstacles that genuinely block the target: "
        "those stacked directly on top of the target, listed in feedback.blocking_instance_ids, "
        "or immediately obstructing the target's grasp space. Do not include distant or unrelated obstacles. "
        "Order candidate_queue from topmost (highest z_max_base) to lowest.\n"
        f"State: {json.dumps(payload_summary, ensure_ascii=False)}"
    )
    body = {
        "model": model_name,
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
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content[content.index("{"):content.rindex("}") + 1])
    action = parsed["action"]
    queue = parsed.get("candidate_queue", [])
    if action not in ("ATTEMPT_GRASP", "CLEAR_OBSTACLE", "ABORT"):
        raise ValueError("unsupported VLM action")
    if not isinstance(queue, list) or any(type(item) is not int for item in queue):
        raise ValueError("VLM candidate_queue must contain integer IDs")
    return action, queue, str(parsed.get("reason", "vlm"))


def _instance_summary(instance_id, label, mask, xyz, pose):
    pixels = (mask > 0) & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)
    y, x = np.nonzero(pixels)
    if not len(x):
        return None, None
    camera_points = xyz[y, x]
    points = camera_points @ pose[:3, :3].T + pose[:3, 3]
    return {
        "instance_id": instance_id, "body_name": str(label), "label": str(label),
        "bbox_xyxy": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
        "center_base": np.median(points, axis=0).tolist(),
        "z_min_base": float(points[:, 2].min()), "z_max_base": float(points[:, 2].max()),
        "valid_points": len(x),
    }, float(np.median(camera_points[:, 2]))


def assess_real_clear_candidates(bgr, xyz, target_mask, label, rows, pose, *, after_observation, target_missing):
    """Use current-frame, rule-eligible objects as the only available clear choices."""
    started = perf_counter()
    report = {
        "source": "real_policy_fallback", "action": None, "reason": "vlm_api_not_configured",
        "candidate_queue": [], "id_to_detection": {}, "selected_detection_idx": None,
        "after_observation": after_observation, "target_missing": target_missing,
    }
    try:
        from grasp_simulation.sim_pipeline.config_loader import load_vlm_config

        config = load_vlm_config()
        endpoint = config["api_base"].strip()
        if not endpoint:
            return None, report
        report.update(model_name=config["model_name"], timeout_s=config["timeout_s"])
        if urlsplit(endpoint).hostname == "dashscope.aliyuncs.com" and not config["api_key"].strip():
            report["reason"] = "vlm_api_key_missing"
            return None, report
        pose = pose()
        target, target_depth = (None, None) if target_missing else _instance_summary(
            0, label, target_mask, xyz, pose)
        summaries = [dict(target, depth_delta_m=0.0, expanded_iou=1.0)] if target is not None else []
        by_id = {}
        blocking_ratio = {}
        for idx, row in enumerate(rows, 1):
            summary, depth = _instance_summary(idx, row["label"], row["mask"], xyz, pose)
            if summary is None:
                continue
            summaries.append(dict(
                summary, depth_delta_m=depth - target_depth if target_depth is not None else 0.0,
                expanded_iou=float(row.get("iou_with_target", 0.0)),
                overlap_ratio=float(row.get("overlap_ratio", 0.0)),
                amodal_block_score=float(row.get("amodal_block_score", 0.0)),
                corridor_score=float(row.get("corridor_score", 0.0)),
            ))
            blocking_ratio[str(idx)] = float(row.get("overlap_ratio", 0.0))
            by_id[idx] = row
        report["id_to_detection"] = {idx: {"idx": int(row["idx"]), "label": row["label"]}
                                     for idx, row in by_id.items()}
        if not by_id or (target is None and not target_missing):
            report["reason"] = "insufficient_same_frame_depth"
            return None, report

        feedback = None
        if after_observation and not target_missing:
            feedback = {"status": "UNGRASPABLE", "failure_reason": "NO_VERIFIED_TARGET_GRASP",
                        "blocking_instance_ids": list(by_id), "blocking_ratio": blocking_ratio}
        payload = {"target_id": 0, "target_label": str(label), "instances": summaries,
                   "cleared_ids": [], "failed_ids": [], "feedback": feedback}
        marked = render_som_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), summaries, 0)
        action, queue, reason = request_clear_decision(
            marked, payload, api_base=endpoint,
            api_key=config["api_key"] or "EMPTY", model_name=config["model_name"],
            timeout_s=config["timeout_s"],
        )
        selected = next((by_id[idx] for idx in queue if idx in by_id), None) if action == "CLEAR_OBSTACLE" else None
        if action == "CLEAR_OBSTACLE" and selected is None:
            action, reason = "ABORT", "vlm_returned_no_eligible_detection"
        report.update(source="vlm", action=action, candidate_queue=queue, reason=reason)
        if selected is not None:
            report["selected_detection_idx"] = int(selected["idx"])
        return selected, report
    except (OSError, KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
        # Keep URLs, credentials and remote response bodies out of run logs.
        report["reason"] = f"vlm_unavailable:{type(exc).__name__}"
        return None, report
    finally:
        report["elapsed_s"] = perf_counter() - started
