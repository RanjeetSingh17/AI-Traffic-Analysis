from collections import Counter, defaultdict, deque
from pathlib import Path
import csv
import json
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

BIN_SECONDS = 300


def cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def crossing_direction(a, b, poly):
    # Intersection of directed motion segment with finite gate segments.
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = b - a
    for c, d in zip(poly[:-1], poly[1:]):
        c, d = np.asarray(c, float), np.asarray(d, float)
        s = d - c
        den = cross2(r, s)
        if abs(den) < 1e-9:
            continue
        u = cross2(c - a, s) / den
        v = cross2(c - a, r) / den
        if 0 < u <= 1 and 0 <= v <= 1:
            return 1 if cross2(s, r) > 0 else -1
    return 0


def in_polygon(p, polygon):
    return (
        cv2.pointPolygonTest(
            np.asarray(polygon, np.float32), tuple(map(float, p)), False
        )
        >= 0
    )


def ground_point(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2] if abs(q[2]) > 1e-9 else np.array([np.nan, np.nan])


def get_scene(path, w, h):
    s = json.loads(Path(path).read_text())
    if s.get("fixed_camera") is not True or s["frame_size"] != [w, h]:
        raise ValueError("Fixed camera and exact frame dimensions required.")
    lanes = s["lanes"]
    gates = s["gates"]
    if "ALL" in lanes:
        raise ValueError("ALL is reserved for the combined scene")
    if not lanes or not gates:
        raise ValueError("Configure at least one lane and gate")
    masks = {}
    for name, lane in lanes.items():
        p = np.asarray(lane["polygon"], np.float32)
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or len(p) < 3
            or not np.isfinite(p).all()
            or cv2.contourArea(p) <= 0
        ):
            raise ValueError(name)
        if (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
            raise ValueError(f"{name}: lane points outside frame")
        length = lane.get("length_m")
        if length is not None and (not np.isfinite(length) or length <= 0):
            raise ValueError("Invalid lane length")
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [p.astype(np.int32)], 1)
        if not mask.any() or any(np.any(mask & m) for m in masks.values()):
            raise ValueError("Lane masks overlap or are empty; edit polygons")
        masks[name] = mask
    for name, g in gates.items():
        p = np.asarray(g["points"], float)
        if (
            g["lane"] not in lanes
            or p.ndim != 2
            or p.shape[1] != 2
            or len(p) < 2
            or not np.isfinite(p).all()
            or (np.linalg.norm(np.diff(p, axis=0), axis=1) == 0).any()
        ):
            raise ValueError(name)
        if (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
            raise ValueError(f"{name}: gate points outside frame")
    H = None
    a = np.asarray(s.get("road_image_points", []), float)
    b = np.asarray(s.get("road_world_points_m", []), float)
    if len(a) or len(b):
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1] != 2
            or len(a) < 4
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Need 4+ valid paired calibration points")
        H, _ = cv2.findHomography(a, b, 0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError("Degenerate road calibration")
        print(
            "Calibration fit RMSE (m):",
            np.sqrt(
                np.mean(
                    np.sum((np.array([ground_point(H, p) for p in a]) - b) ** 2, axis=1)
                )
            ),
        )
        print("Validate independently with additional surveyed points or known speeds.")
    else:
        print(
            "No calibration: speed and stopped alerts disabled; no physical density without measured lengths."
        )
    return s, H, masks


class VehicleTracker:
    def __init__(self, weights, imgsz, conf, device):
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.model = YOLO(str(weights))

    def update(self, frame):
        opts = dict(imgsz=self.imgsz, device=self.device, conf=self.conf, verbose=False)
        result = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", **opts
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [
            (int(i), int(c), float(v), b)
            for i, c, v, b in zip(
                boxes.id.cpu().numpy(),
                boxes.cls.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.xyxy.cpu().numpy(),
            )
        ]


def new_acc():
    return dict(
        frames=0,
        vehicles=0.0,
        occupancy=0.0,
        speed_sum=0.0,
        speed_n=0,
        stopped=0.0,
        crossings=0,
    )


def process_video(
    video, scene_file, weights, out, imgsz, conf, device, progress=None
):
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(3))
    h = int(cap.get(4))
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or min(w, h) <= 0:
        cap.release()
        raise ValueError("Invalid video/FPS")
    scene, H, masks = get_scene(scene_file, w, h)
    lanes = scene["lanes"]
    gates = scene["gates"]
    start = (
        pd.to_datetime(scene["start_utc"], utc=True) if scene.get("start_utc") else None
    )
    if start is not None and pd.isna(start):
        raise ValueError("Invalid start_utc")
    # Full-frame road geometry. Process every frame; no silent temporal subsampling.
    tracker = VehicleTracker(weights, imgsz, conf, device)
    classes = tracker.model.names
    writer = cv2.VideoWriter(
        str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("MP4 writer unavailable")
    trajectories = defaultdict(deque)
    smooth = defaultdict(lambda: deque(maxlen=5))
    class_votes = defaultdict(Counter)
    stopped_since = {}
    prev = {}
    seen = set()
    totals = Counter()
    entered = Counter()
    gate_anchors = {}
    acc = {k: new_acc() for k in ["ALL", *lanes]}
    current_bin = 0
    n = 0
    lane_area = {k: int(m.sum()) for k, m in masks.items()}
    all_mask = np.logical_or.reduce(list(masks.values())).astype(np.uint8)
    all_area = int(all_mask.sum())
    length_all = (
        sum(l["length_m"] for l in lanes.values())
        if all(l.get("length_m") for l in lanes.values())
        else None
    )
    frame_fields = [
        "frame",
        "time_s",
        "track_id",
        "class",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "lane",
        "ground_x_m",
        "ground_y_m",
        "speed_kmh",
        "stopped",
    ]
    event_fields = ["frame", "time_s", "gate", "lane", "track_id", "class", "direction"]
    metric_fields = [
        "timestamp",
        "bin_start_s",
        "lane",
        "duration_s",
        "complete",
        "mean_vehicle_count",
        "occupancy_pct",
        "mean_speed_kmh",
        "density_veh_per_km_per_lane",
        "crossings",
        "flow_veh_per_hour",
        "mean_stopped_count",
    ]

    def flush(mw, bin_id, frames):
        if frames <= 0:
            return
        duration = frames / fps
        complete = abs(duration - BIN_SECONDS) <= 1 / fps + 1e-6
        for lane, a in acc.items():
            length = length_all if lane == "ALL" else lanes[lane].get("length_m")
            mw.writerow(
                dict(
                    timestamp=(
                        (start + pd.Timedelta(seconds=bin_id * BIN_SECONDS)).isoformat()
                        if start is not None
                        else ""
                    ),
                    bin_start_s=bin_id * BIN_SECONDS,
                    lane=lane,
                    duration_s=duration,
                    complete=complete,
                    mean_vehicle_count=a["vehicles"] / frames,
                    occupancy_pct=100 * a["occupancy"] / frames,
                    mean_speed_kmh=(
                        a["speed_sum"] / a["speed_n"] if a["speed_n"] else np.nan
                    ),
                    density_veh_per_km_per_lane=(
                        1000 * a["vehicles"] / frames / length if length else np.nan
                    ),
                    crossings=a["crossings"],
                    flow_veh_per_hour=3600 * a["crossings"] / duration,
                    mean_stopped_count=(
                        a["stopped"] / frames if H is not None else np.nan
                    ),
                )
            )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    trails = defaultdict(lambda: deque(maxlen=30))
    try:
        with open(out / "tracks.csv", "w", newline="") as tf, open(
            out / "crossings.csv", "w", newline=""
        ) as ef, open(out / "metrics.csv", "w", newline="") as mf:
            tw = csv.DictWriter(tf, fieldnames=frame_fields)
            tw.writeheader()
            ew = csv.DictWriter(ef, fieldnames=event_fields)
            ew.writeheader()
            mw = csv.DictWriter(mf, fieldnames=metric_fields)
            mw.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = n / fps
                bidx = int(t // BIN_SECONDS)
                if bidx != current_bin:
                    flush(mw, current_bin, acc["ALL"]["frames"])
                    mf.flush()
                    acc = {k: new_acc() for k in ["ALL", *lanes]}
                    current_bin = bidx
                tracks = tracker.update(frame)
                lane_boxes = defaultdict(list)
                lane_speeds = defaultdict(list)
                lane_stopped = Counter()
                for tid, c, conf, box in tracks:
                    if not 0 <= c < len(classes):
                        continue
                    x1, y1, x2, y2 = map(float, box)
                    p = np.array([(x1 + x2) / 2, y2])
                    class_votes[tid][classes[c]] += 1
                    cls = class_votes[tid].most_common(1)[0][0]
                    lane = next(
                        (k for k, l in lanes.items() if in_polygon(p, l["polygon"])),
                        None,
                    )
                    old = prev.get(tid)
                    prev[tid] = (t, p, lane)
                    if old and t - old[0] > 1:
                        trajectories[tid].clear()
                        trails[tid].clear()
                        smooth[tid].clear()
                        stopped_since.pop(tid, None)
                        for gate in gates:
                            gate_anchors.pop((tid, gate), None)
                    speed = np.nan
                    gp = np.array([np.nan, np.nan])
                    stopped = False
                    if lane is not None:
                        lane_boxes[lane].append((x1, y1, x2, y2))
                        if H is not None:
                            gp = ground_point(H, p)
                            hist = trajectories[tid]
                            if np.isfinite(gp).all():
                                hist.append((t, gp, p))
                                while len(hist) > 1 and t - hist[0][0] > 1.0:
                                    hist.popleft()
                                if len(hist) > 1 and t - hist[0][0] >= 0.5:
                                    v = (
                                        3.6
                                        * np.linalg.norm(gp - hist[0][1])
                                        / (t - hist[0][0])
                                    )
                                    if v <= 180:
                                        smooth[tid].append(v)
                                        speed = float(np.median(smooth[tid]))
                                if np.isfinite(speed):
                                    lane_speeds[lane].append(speed)
                                if np.isfinite(speed) and speed < 5:
                                    stopped_since.setdefault(tid, t)
                                    stopped = t - stopped_since[tid] >= 10
                                else:
                                    stopped_since.pop(tid, None)
                        if stopped:
                            lane_stopped[lane] += 1
                    else:
                        trajectories[tid].clear()
                        smooth[tid].clear()
                        stopped_since.pop(tid, None)
                    # Use finite polyline and 2px deadband to avoid counting jitter at gate.
                    for gate, g in gates.items():
                        key = (tid, gate)
                        if key in seen:
                            continue
                        if lane != g["lane"] and (old is None or old[2] != g["lane"]):
                            gate_anchors.pop(key, None)
                            continue
                        pts = np.asarray(g["points"], np.float32)
                        # Distance from point to each finite segment.
                        a = pts[:-1]
                        vec = pts[1:] - a
                        u = np.clip(
                            np.sum((p - a) * vec, axis=1) / np.sum(vec * vec, axis=1),
                            0,
                            1,
                        )
                        dist = np.min(
                            np.linalg.norm(p - (a + u[:, None] * vec), axis=1)
                        )
                        if dist < 2:
                            continue
                        anchor = gate_anchors.get(key)
                        gate_anchors[key] = (t, p.copy())
                        if anchor is None or t - anchor[0] > 1:
                            continue
                        direction = crossing_direction(anchor[1], p, pts)
                        if direction:
                            seen.add(key)
                            direct = "positive" if direction > 0 else "negative"
                            totals[(gate, cls, direct)] += 1
                            acc[g["lane"]]["crossings"] += 1
                            acc["ALL"]["crossings"] += 1
                            ew.writerow(
                                dict(
                                    frame=n + 1,
                                    time_s=t,
                                    gate=gate,
                                    lane=g["lane"],
                                    track_id=tid,
                                    **{"class": cls},
                                    direction=direct,
                                )
                            )
                    tw.writerow(
                        dict(
                            frame=n + 1,
                            time_s=t,
                            track_id=tid,
                            **{"class": cls},
                            confidence=conf,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            lane=lane or "",
                            ground_x_m=gp[0],
                            ground_y_m=gp[1],
                            speed_kmh=speed,
                            stopped=stopped,
                        )
                    )
                    col = (0, 0, 255) if stopped else (0, 200, 70)
                    a = (int(x1), int(y1))
                    b = (int(x2), int(y2))
                    cv2.rectangle(frame, a, b, col, 2)
                    label = (
                        f"{cls} #{tid}"
                        + (f" {speed:.1f} km/h" if np.isfinite(speed) else "")
                        + (" STOPPED" if stopped else "")
                    )
                    cv2.putText(
                        frame,
                        label,
                        (a[0], max(15, a[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        col,
                        2,
                    )
                    trail = trails[tid]
                    trail.append(p.copy())
                    if len(trail) > 1:
                        cv2.polylines(frame, [np.array(trail, np.int32)], False, col, 2)
                union = np.zeros((h, w), np.uint8)
                for lane, mask in masks.items():
                    cover = np.zeros((h, w), np.uint8)
                    for x1, y1, x2, y2 in lane_boxes[lane]:
                        a, b = int(np.clip(x1, 0, w)), int(np.clip(x2, 0, w))
                        c, d = int(np.clip(y1, 0, h)), int(np.clip(y2, 0, h))
                        cover[c:d, a:b] = 1
                    cover &= mask
                    union |= cover
                    a = acc[lane]
                    a["frames"] += 1
                    a["vehicles"] += len(lane_boxes[lane])
                    a["occupancy"] += cover.sum() / lane_area[lane]
                    a["speed_sum"] += sum(lane_speeds[lane])
                    a["speed_n"] += len(lane_speeds[lane])
                    a["stopped"] += lane_stopped[lane]
                    cv2.polylines(
                        frame,
                        [np.asarray(lanes[lane]["polygon"], np.int32)],
                        True,
                        (255, 180, 0),
                        2,
                    )
                a = acc["ALL"]
                a["frames"] += 1
                a["vehicles"] += sum(map(len, lane_boxes.values()))
                a["occupancy"] += union.sum() / all_area
                a["speed_sum"] += sum(map(sum, lane_speeds.values()))
                a["speed_n"] += sum(map(len, lane_speeds.values()))
                a["stopped"] += sum(lane_stopped.values())
                for gate, g in gates.items():
                    cv2.polylines(
                        frame,
                        [np.asarray(g["points"], np.int32)],
                        False,
                        (0, 255, 255),
                        3,
                    )
                cv2.putText(
                    frame,
                    f"Gate crossings: {sum(totals.values())} | ROI vehicles: {sum(map(len,lane_boxes.values()))}",
                    (20, 35),
                    0,
                    0.8,
                    (0, 255, 255),
                    2,
                )
                writer.write(frame)
                last_frame = frame
                n += 1
                if n == 1 or n % max(1, round(fps)) == 0:
                    cv2.imwrite(str(out / "preview.jpg"), frame)
                    if progress:
                        progress(n, total_frames, frame)
                # Release inactive histories; keep gate IDs to ensure no duplicate counts.
                if n % max(1, int(fps * 10)) == 0:
                    for tid, (last, _, _) in list(prev.items()):
                        if t - last > 10:
                            prev.pop(tid)
                            trails.pop(tid, None)
                            trajectories.pop(tid, None)
                            smooth.pop(tid, None)
                            stopped_since.pop(tid, None)
                            class_votes.pop(tid, None)
                            for gate in gates:
                                gate_anchors.pop((tid, gate), None)
            flush(mw, current_bin, acc["ALL"]["frames"])
    finally:
        cap.release()
        writer.release()
    if n:
        cv2.imwrite(str(out / "preview.jpg"), last_frame)
    if not n:
        raise RuntimeError("No decoded frames")
    pd.DataFrame(
        [(g, c, d, v) for (g, c, d), v in totals.items()],
        columns=["gate", "class", "direction", "count"],
    ).to_csv(out / "count_summary.csv", index=False)
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                source=Path(video).name,
                weights=Path(weights).name,
                tracker="bytetrack",
                confidence=conf,
                image_size=imgsz,
                fps=fps,
                frames=n,
                scene=scene,
            ),
            indent=2,
        )
    )
    del tracker
    torch.cuda.empty_cache()
    return out
