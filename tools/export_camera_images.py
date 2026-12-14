#!/usr/bin/env python3
"""Copy retained experiment RGB captures and log-linked YOLO failures."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import shutil


STAMP = re.compile(r"2026-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d+")
RUN = re.compile(r"2026-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d+_p\d+")
COMPACT = re.compile(r"(2026)(\d{2})(\d{2})_(\d{6})")
AUXILIARY = ("yolo_instances.png", "selected_target_mask.png", "selected_target_overlay.png",
             "active_target_memory_mask.png", "active_target_memory_segmentation_report.json",
             "active_target_appearance_report.json")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def identity(path):
    for part in path.parts:
        if match := RUN.fullmatch(part):
            return match[0]
    for part in reversed(path.parts):
        if match := COMPACT.search(part):
            return part
    return "unassigned"


def stamps(value):
    return STAMP.findall(str(value))


def capture_metadata(path):
    for name in ("view.json", "metadata.json"):
        data = read_json(path.parent / name)
        if data:
            return data
    return {}


def day_of(path, metadata=None):
    capture = (metadata or {}).get("capture_source_dir", "")
    found = stamps(capture) or stamps(path.parent)
    if found:
        return found[-1][:10]
    match = COMPACT.search(str(path))
    return "-".join(match.groups()[:3]) if match else None


def safe_name(value):
    return re.sub(r"[^\w.-]+", "_", str(value)).strip("._")[:150]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(row.get(key), ensure_ascii=False)
                                   if isinstance(row.get(key), (list, dict)) else row.get(key, ""))
                             for key in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("logs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="2026-12-03")
    parser.add_argument("--end", default="2026-12-06")
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing export: {output}")
    source = args.source.resolve()
    paths = list(source.rglob("*"))
    print("Scanned paths:", len(paths), flush=True)
    captures = {}
    videos = []
    for path in paths:
        if path.name != "color.png" and not (path.suffix.lower() in (".jpg", ".jpeg")
                                             and "wrist_rgb" in path.parts):
            continue
        metadata = capture_metadata(path) if path.name == "color.png" else {}
        day = day_of(path, metadata)
        if day is None or not start <= date.fromisoformat(day) <= end:
            continue
        rid = identity(path)
        if path.name != "color.png":
            videos.append(dict(path=path, day=day, run_id=rid))
            continue
        sha = digest(path)
        key = (rid, sha)
        record = captures.setdefault(key, dict(day=day, run_id=rid, sha256=sha,
                        sources=[], aliases=set(), labels=set(), metadata=[]))
        record["sources"].append(path)
        record["aliases"].update(stamps(path.parent.name))
        record["aliases"].update(stamps(Path(metadata.get("capture_source_dir", "")).name))
        label = metadata.get("label") or metadata.get("view_label")
        if label:
            record["labels"].add(str(label))
        record["metadata"].append(metadata)
    print("Unique RGB captures:", len(captures), "wrist frames:", len(videos), flush=True)

    # Link each logged detector call to the actual capture timestamp, never
    # label every image of a failed experiment as a YOLO failure.
    events = defaultdict(lambda: dict(reasons=[], evidence=[], instance_counts=[], recovery=[]))
    logs_to_copy = {}
    run_targets = {}
    relevant_runs = {record["run_id"] for record in captures.values()}
    for path in paths:
        if path.name != "experiment_results.jsonl":
            continue
        for line in path.read_text(errors="replace").splitlines():
            try:
                result = json.loads(line)
            except ValueError:
                continue
            rid = str(result.get("run_id", ""))
            if rid in relevant_runs:
                run_targets[rid] = result.get("target")
    for path in paths:
        if path.name != "terminal.log":
            continue
        current = None
        active_run = identity(path)
        last_by_view = {}
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            capture = re.search(r"\[cloud\]\[diagnostics\] view saved:\s*(.+)", line)
            if capture:
                found = stamps(capture[1])
                if found:
                    current = found[-1]
                rid = RUN.search(capture[1])
                if rid:
                    active_run = rid[0]
            detection = re.search(r"\[yolo\]\s*(?:(active_\w+)\s+)?instances=(\d+)\s+overlay=(.+)", line)
            if detection:
                found = stamps(detection[3])
                current = found[-1] if found else current
                label = detection[1] or "initial"
                if current:
                    last_by_view[label] = current
                    event = events[(active_run, current)]
                    event["view"] = label
                    count = int(detection[2])
                    event["instance_counts"].append(count)
                    if count == 0:
                        event["reasons"].append("zero_yolo_candidates")
                        event["evidence"].append(dict(log=str(path), line=number, text=line))
            failure = ("YOLO target reselection failed" in line or "target reselection found no usable target" in line
                       or "initial-image match failed" in line)
            recovery = "[active][memory]" in line or ("[active][identity]" in line and "recovered" in line)
            if (failure or recovery) and current:
                view = re.search(r"\b(active_(?:center|side\d+))\b", line)
                stamp = last_by_view.get(view[1], current) if view else current
                event = events[(active_run, stamp)]
                if failure:
                    reason = ("identity_ambiguous" if "ambiguous" in line else
                              "target_position_mismatch" if "nearest " in line else
                              "target_not_reidentified")
                    event["reasons"].append(reason)
                else:
                    event["recovery"].append(line)
                event["evidence"].append(dict(log=str(path), line=number, text=line))
                if view:
                    event["view"] = view[1]

    output.mkdir(parents=True)
    copied = []

    def copy_verified(original, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
        actual, expected = digest(destination), digest(original)
        if actual != expected:
            raise ValueError(f"Copy checksum mismatch: {destination}")
        copied.append(dict(source=str(original), destination=str(destination.relative_to(output)),
                           sha256=actual, bytes=destination.stat().st_size))

    rows = []
    matched_events = set()
    for index, record in enumerate(sorted(captures.values(), key=lambda r:(r["day"], r["run_id"], sorted(r["aliases"]))), 1):
        linked = []
        for stamp in sorted(record["aliases"]):
            key = (record["run_id"], stamp)
            if key in events:
                linked.append(events[key]); matched_events.add(key)
        labels = sorted(record["labels"] | {e["view"] for e in linked if e.get("view")})
        label = next((label for label in labels if label.startswith("active_")), labels[0] if labels else "unknown")
        kind = "侧视图" if "side" in label else "主视图" if label in ("initial", "center", "active_center") else "其他视图"
        reasons = sorted({reason for event in linked for reason in event["reasons"]})
        evidence = [line for event in linked for line in event["evidence"]]
        recovery = [line for event in linked for line in event["recovery"]]
        stamp = min(record["aliases"]) if record["aliases"] else f"capture_{index:04d}"
        name = safe_name(f"{stamp}_{label}_{record['sha256'][:8]}")
        relative = Path(record["day"]) / safe_name(record["run_id"]) / kind / name
        destination = output / "全部相机视图" / relative
        copy_verified(record["sources"][0], destination / "color.png")
        aux_sources = {}
        for original in record["sources"]:
            for filename in AUXILIARY:
                candidate = original.parent / filename
                if candidate.is_file():
                    aux_sources.setdefault(filename, candidate)
        for filename, candidate in aux_sources.items():
            copy_verified(candidate, destination / filename)
        row = dict(date=record["day"], run_id=record["run_id"], capture_stamp=stamp,
                   target=run_targets.get(record["run_id"]), view=label, view_group=kind,
                   yolo_failure=bool(reasons), failure_reasons=reasons,
                   instance_counts=[n for e in linked for n in e["instance_counts"]],
                   recovery=recovery, evidence=evidence, sha256=record["sha256"],
                   original_paths=[str(p) for p in record["sources"]],
                   raw_image=str((destination / "color.png").relative_to(output)), failure_image="",
                   yolo_overlay_available="yolo_instances.png" in aux_sources,
                   log_evidence_available=bool(linked))
        if reasons:
            failed = output / "YOLO识别失败重点图" / relative
            copy_verified(record["sources"][0], failed / "color.png")
            for filename, candidate in aux_sources.items():
                copy_verified(candidate, failed / filename)
            row["failure_image"] = str((failed / "color.png").relative_to(output))
            for line in evidence:
                logs_to_copy[line["log"]] = Path(line["log"])
            (failed / "识别记录.json").write_text(json.dumps(row, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (destination / "来源与识别记录.json").write_text(json.dumps(row, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        rows.append(row)
    for record in videos:
        original = record["path"]
        destination = output / "腕部连续RGB帧" / record["day"] / safe_name(record["run_id"]) / original.name
        copy_verified(original, destination)
    for original in logs_to_copy.values():
        copy_verified(original, output / "识别失败日志依据" / safe_name(original.parent.name) / "terminal.log")
    unmatched = [dict(run_id=rid, capture_stamp=stamp, **event) for (rid, stamp), event in events.items()
                 if event["reasons"] and (rid, stamp) not in matched_events
                 and start <= date.fromisoformat(stamp[:10]) <= end]
    fields = ["date", "run_id", "capture_stamp", "target", "view", "view_group", "yolo_failure",
              "failure_reasons", "instance_counts", "recovery", "raw_image", "failure_image",
              "yolo_overlay_available", "log_evidence_available", "sha256", "original_paths", "evidence"]
    write_csv(output / "全部视图清单.csv", rows, fields)
    failures = [r for r in rows if r["yolo_failure"]]
    write_csv(output / "YOLO识别失败清单.csv", failures, fields)
    (output / "有失败记录但原图缺失.json").write_text(json.dumps(unmatched, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_csv(output / "复制校验清单.csv", copied, ["source", "destination", "sha256", "bytes"])
    summary = dict(date_range=[args.start, args.end], source=str(source), output=str(output),
                   retained_experiments_with_images=len({r["run_id"] for r in rows}),
                   unique_rgb_captures=len(rows), source_rgb_files=sum(len(r["sources"]) for r in captures.values()),
                   main_views=sum(r["view_group"]=="主视图" for r in rows),
                   side_views=sum(r["view_group"]=="侧视图" for r in rows),
                   other_views=sum(r["view_group"]=="其他视图" for r in rows),
                   yolo_failure_views=len(failures), failure_reason_counts=dict(Counter(reason for r in failures for reason in r["failure_reasons"])),
                   failures_with_missing_rgb=len(unmatched), wrist_continuous_frames=len(videos),
                   by_date={day:dict(rgb=sum(r["date"]==day for r in rows),
                                   yolo_failure=sum(r["date"]==day for r in failures)) for day in sorted({r["date"] for r in rows})},
                   all_copies_sha256_verified=True, copied_files=len(copied), copied_bytes=sum(r["bytes"] for r in copied))
    (output / "统计.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    body = ["<!doctype html><meta charset='utf-8'><title>四天相机图片</title>",
            "<style>body{font:16px sans-serif;max-width:1200px;margin:30px auto;background:#f4f5f7} "
            "article{background:white;padding:16px;margin:12px 0;border-radius:8px}img{max-width:800px;width:100%} "
            "summary{cursor:pointer;padding:12px}</style>",
            f"<h1>{args.start} 至 {args.end} 实验相机图片</h1><p>包含初始、中心、左右侧视图；原始图像按实验内内容去重，失败图片另有独立副本。</p>",
            "<p>YOLO失败包含零候选、目标未重识别及身份/位置检查失败；不把点云融合失败直接算作YOLO失败。没有日志证据的图片不推断成败。</p>"]
    for title, selected in [("YOLO识别失败重点图", failures), ("全部主视图与侧视图", rows)]:
        body.append(f"<h2>{html.escape(title)}（{len(selected)} 张）</h2>")
        for row in selected:
            image = row["failure_image"] if title.startswith("YOLO") else row["raw_image"]
            caption = f"{row['run_id']} / {row['capture_stamp']} / {row['view']} / {', '.join(row['failure_reasons']) or '未记录YOLO失败'}"
            body.append(f"<details><summary>{html.escape(caption)}</summary><article><a href='{html.escape(image, quote=True)}'>打开原图</a><br>"
                        f"<img loading='lazy' src='{html.escape(image, quote=True)}'><pre>{html.escape(json.dumps(row['evidence'],ensure_ascii=False,indent=2))}</pre></article></details>")
    (output / "图片索引.html").write_text("\n".join(body), encoding="utf-8")
    (output / "说明.txt").write_text(
        "整理范围：2026-12-03 至 2026-12-06，当前 logs 中仍保留的原始相机图像。\n"
        "全部相机视图：按日期、实验、主/侧视图保存；同一实验内完全相同的原图去重，来源全部写入清单。\n"
        "YOLO识别失败重点图：额外复制有明确失败日志的原图、已有检测叠图/分割掩码及日志依据。\n"
        "腕部连续RGB帧：实验保留的腕部录像采样帧，单独保存。\n"
        "零候选、目标未匹配、位置偏差、身份歧义分别标记，不能全部解释为分割模型零输出。\n"
        "未保存终端日志的视图无法判断YOLO是否失败，已标记证据不可用；不会重新推理冒充当时结果。\n"
        "原日志未修改。此前已删除且无原图的实验无法恢复；缺少叠图时仍保留原始RGB。\n"
        "所有复制文件均与来源逐一核对 SHA-256，详见复制校验清单.csv。\n"
        "打开 图片索引.html 可浏览图片；CSV 使用 UTF-8 BOM，可用表格软件打开。\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
