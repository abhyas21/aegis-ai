import argparse
import json
import math
import os
import subprocess
import struct
import sys
import threading
import time
from collections import defaultdict

import cv2
import numpy as np
from picamera2 import Picamera2

from internet_emergency_workflow import NoSimEmergencyWorkflow

try:
    from gpiozero import OutputDevice
    from gpiozero.exc import BadPinFactory, GPIODeviceError
except ImportError:
    OutputDevice = None
    BadPinFactory = GPIODeviceError = Exception

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
DISTANCE_PRIORS = {
    "person": ("h", 170.0),
    "bicycle": ("w", 175.0),
    "car": ("w", 180.0),
    "motorcycle": ("w", 80.0),
    "bus": ("w", 255.0),
    "truck": ("w", 250.0),
    "bottle": ("h", 25.0),
    "chair": ("h", 90.0),
    "dog": ("h", 60.0),
    "cat": ("h", 30.0),
    "tv": ("w", 100.0),
    "laptop": ("w", 35.0),
    "cell phone": ("h", 15.0),
}
ALERT_COLORS = {
    "safe": (0, 220, 0),
    "caution": (0, 215, 255),
    "danger": (0, 0, 255),
}
ALERT_PRIORITY = {"safe": 0, "caution": 1, "danger": 2}
ALERT_REASON_PRIORITY = {
    None: 0,
    "approaching camera": 1,
    "near camera": 2,
    "moving sideways": 2,
    "erratic movement": 3,
    "toward person": 4,
    "threat nearby": 4,
    "dangerous object": 5,
    "dangerous object near person": 6,
}
DEFAULT_DANGER_LABELS = ("knife", "scissors", "baseball bat", "fork")
FOCUS_ALERT_REASONS = {
    "near camera",
    "approaching camera",
    "toward person",
    "threat nearby",
    "dangerous object",
    "dangerous object near person",
    "erratic movement",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Raspberry Pi live object detection (OpenCV DNN + ONNX)")
    parser.add_argument(
        "--model",
        default="yolov5n.onnx",
        help="Path to ONNX model. Defaults to the lightweight YOLOv5 nano export.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Inference size. Defaults to 640 for ONNX and 320 for .pt segmentation models.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.12,
        help="Confidence threshold. Lower values detect more objects at the cost of more false positives.",
    )
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=50, help="Maximum objects to keep per frame")
    parser.add_argument("--track-max-age", type=float, default=1.0, help="Seconds to keep a track alive without a new match")
    parser.add_argument("--track-iou", type=float, default=0.18, help="IoU threshold used to match detections to existing tracks")
    parser.add_argument(
        "--min-track-samples",
        type=int,
        default=3,
        help="Minimum matched samples before motion alerts are treated as reliable",
    )
    parser.add_argument(
        "--approach-score-threshold",
        type=float,
        default=0.18,
        help="How strong the size-growth trend must be before an object is treated as approaching the camera",
    )
    parser.add_argument(
        "--alert-hold",
        type=float,
        default=1.2,
        help="Seconds to keep the alert color visible after a motion event is detected",
    )
    parser.add_argument(
        "--near-box-area",
        type=float,
        default=0.12,
        help="Mark an object as near when its box covers at least this fraction of the frame area",
    )
    parser.add_argument(
        "--near-box-height",
        type=float,
        default=0.55,
        help="Mark an object as near when its box height reaches this fraction of the frame height",
    )
    parser.add_argument(
        "--near-distance-cm",
        type=float,
        default=80.0,
        help="Mark an object as near when estimated distance is at or below this value in cm",
    )
    parser.add_argument(
        "--danger-labels",
        default=",".join(DEFAULT_DANGER_LABELS),
        help=(
            "Comma-separated object labels to treat as dangerous. "
            "For the built-in COCO models this works for labels like knife, scissors, and baseball bat."
        ),
    )
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--event-interval", type=float, default=1.0, help="Seconds between detection event summaries")
    parser.add_argument(
        "--detail-tiles",
        type=int,
        default=3,
        help="Grid size for the small-object detail pass. 1 disables it, 2 scans a 2x2 grid.",
    )
    parser.add_argument(
        "--detail-interval",
        type=float,
        default=0.18,
        help="Seconds between detail-tile scans for far/small objects",
    )
    parser.add_argument(
        "--detail-overlap",
        type=float,
        default=0.24,
        help="Tile overlap fraction used by the detail pass",
    )
    parser.add_argument(
        "--detail-size",
        type=int,
        default=None,
        help="Inference size used for the zoomed detail tiles. Defaults to a larger size than the full-frame pass.",
    )
    parser.add_argument(
        "--detail-burst",
        type=int,
        default=2,
        help="How many zoomed detail tiles to process each detail cycle.",
    )
    parser.add_argument(
        "--detail-zoom",
        type=float,
        default=1.35,
        help="Extra zoom applied to detail tiles. Higher values magnify distant objects more.",
    )
    parser.add_argument(
        "--estimate-distance",
        action="store_true",
        help="Show approximate distance in cm for common classes using a monocular size prior",
    )
    parser.add_argument(
        "--focal-length-px",
        type=float,
        default=700.0,
        help="Approximate focal length in pixels used for distance estimation; calibrate this for better accuracy",
    )
    parser.add_argument(
        "--danger-motor-pin",
        type=int,
        default=None,
        help="BCM GPIO pin that drives the vibration motor whenever the alert state turns RED",
    )
    parser.add_argument(
        "--danger-motor-active-low",
        action="store_true",
        help="Invert the motor GPIO output if your driver stage is active-low",
    )
    parser.add_argument(
        "--telegram-bot-token-env",
        default="TELEGRAM_BOT_TOKEN",
        help="Environment variable that stores your Telegram bot token for no-SIM internet alerts",
    )
    parser.add_argument(
        "--user-alert-chat-id",
        help="Telegram chat ID for the protected user's phone",
    )
    parser.add_argument(
        "--guardian-alert-chat-id",
        help="Telegram chat ID for the guardian or emergency contact",
    )
    parser.add_argument(
        "--guardian-phone",
        help="Guardian phone number used by the optional guardian call command",
    )
    parser.add_argument(
        "--guardian-call-command",
        help=(
            "Optional shell command used to place an internet-based call after escalation. "
            "Available placeholders: {guardian_phone}, {reason}, {escalation_reason}, {stream_url}, {maps_url}, {subject_name}"
        ),
    )
    parser.add_argument(
        "--ack-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the protected user to acknowledge a danger alert before escalation",
    )
    parser.add_argument(
        "--incident-cooldown",
        type=float,
        default=90.0,
        help="Minimum seconds between new remote danger incidents",
    )
    parser.add_argument(
        "--stream-port",
        type=int,
        default=8081,
        help="Local HTTP port used for the no-SIM live-view link",
    )
    parser.add_argument(
        "--gps-port",
        default="/dev/ttyS0",
        help="Serial port used to read GPS for internet alerts",
    )
    parser.add_argument(
        "--gps-baud",
        type=int,
        default=9600,
        help="GPS baud rate for internet alerts",
    )
    parser.add_argument(
        "--gps-timeout",
        type=float,
        default=4.0,
        help="How long to wait for a GPS fix when building an internet alert",
    )
    parser.add_argument(
        "--subject-name",
        default="Protected user",
        help="Name shown in Telegram alert messages",
    )
    return parser.parse_args()


class DangerMotor:
    def __init__(self, pin=None, active_low=False):
        self.pin = pin
        self.active_low = active_low
        self.device = None
        self.active = False

        if pin is None:
            return

        if OutputDevice is None:
            print(
                "WARNING: gpiozero is not installed, so the danger motor output is disabled.",
                file=sys.stderr,
            )
            return

        try:
            self.device = OutputDevice(pin, active_high=not active_low, initial_value=False)
        except (BadPinFactory, GPIODeviceError) as exc:
            print(f"WARNING: could not access GPIO{pin} for the danger motor: {exc}", file=sys.stderr)
            return

        print(
            f"Danger motor armed on BCM GPIO{pin}."
            f"{' Active-low output.' if active_low else ''}",
            flush=True,
        )

    def set_active(self, active):
        active = bool(active)
        if self.device is None or active == self.active:
            return

        self.active = active
        if active:
            self.device.on()
        else:
            self.device.off()

    def close(self):
        if self.device is None:
            return
        self.device.off()
        self.device.close()
        self.active = False


def parse_label_set(raw_value):
    return {item.strip().lower() for item in str(raw_value).split(",") if item.strip()}


def build_remote_workflow(args):
    if not args.user_alert_chat_id:
        return None

    telegram_token = os.environ.get(args.telegram_bot_token_env or "")
    if not telegram_token:
        print(
            f"WARNING: {args.telegram_bot_token_env} is not set, so no-SIM internet alerts are disabled.",
            file=sys.stderr,
            flush=True,
        )
        return None

    try:
        workflow = NoSimEmergencyWorkflow(
            telegram_token=telegram_token,
            user_chat_id=args.user_alert_chat_id,
            guardian_chat_id=args.guardian_alert_chat_id,
            guardian_phone=args.guardian_phone,
            guardian_call_command=args.guardian_call_command,
            ack_timeout_s=args.ack_timeout,
            cooldown_s=args.incident_cooldown,
            stream_port=args.stream_port,
            gps_port=args.gps_port,
            gps_baud=args.gps_baud,
            gps_timeout=args.gps_timeout,
            subject_name=args.subject_name,
        )
    except OSError as exc:
        print(
            f"WARNING: could not start the no-SIM live-view server on port {args.stream_port}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None

    print(
        f"No-SIM alert workflow armed. User chat={args.user_alert_chat_id}, live view={workflow.stream_url}",
        flush=True,
    )
    return workflow


def letterbox(img, new_size=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    dw, dh = (new_size - nw) // 2, (new_size - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = resized
    return canvas, scale, dw, dh


def parse_yolo_output(pred, conf_thres):
    boxes, scores, class_ids = [], [], []
    for det in pred:
        if len(det) < 6:
            continue

        # YOLOv5 exports usually have [cx, cy, w, h, obj, cls...]
        # YOLOv8 exports often have [cx, cy, w, h, cls...] (no obj score).
        if len(det) >= 85:
            obj = float(det[4])
            cls_scores = det[5:]
            cls_id = int(np.argmax(cls_scores))
            cls_conf = float(cls_scores[cls_id])
            score = obj * cls_conf
        else:
            cls_scores = det[4:]
            cls_id = int(np.argmax(cls_scores))
            score = float(cls_scores[cls_id])

        if score < conf_thres:
            continue
        cx, cy, w, h = det[:4]
        x = float(cx - w / 2)
        y = float(cy - h / 2)
        boxes.append([x, y, float(w), float(h)])
        scores.append(score)
        class_ids.append(cls_id)
    return boxes, scores, class_ids


def estimate_distance_cm(label, box, focal_length_px):
    if label not in DISTANCE_PRIORS or focal_length_px <= 0:
        return None

    axis, reference_size_cm = DISTANCE_PRIORS[label]
    _, _, w, h = box
    pixel_size = h if axis == "h" else w
    if pixel_size <= 1:
        return None
    return (reference_size_cm * focal_length_px) / pixel_size


def build_detection_records(indices, boxes, scores, class_ids, estimate_distance, focal_length_px):
    detections = []
    for i in indices:
        x, y, w, h = boxes[i]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cls_id = class_ids[i]
        label = COCO80[cls_id] if 0 <= cls_id < len(COCO80) else f"class_{cls_id}"
        distance_cm = estimate_distance_cm(label, [x, y, w, h], focal_length_px) if estimate_distance else None
        detections.append(
            {
                "label": label,
                "score": scores[i],
                "box": [x, y, w, h],
                "rect": [x1, y1, x2, y2],
                "distance_cm": distance_cm,
                "alert_level": "safe",
                "color": ALERT_COLORS["safe"],
                "alert_reason": None,
                "motion_vector": None,
            }
        )
    return sorted(detections, key=lambda item: (item["box"][0], item["box"][1]))


def build_ultralytics_detection_records(result, estimate_distance, focal_length_px):
    detections = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    polygons = result.masks.xy if result.masks is not None else [None] * len(xyxy)
    names = result.names

    for i, (rect, score, cls_id) in enumerate(zip(xyxy, confs, class_ids)):
        x1, y1, x2, y2 = rect.tolist()
        x = max(0.0, float(x1))
        y = max(0.0, float(y1))
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        label = names.get(cls_id, f"class_{cls_id}") if isinstance(names, dict) else names[cls_id]
        polygon = None
        if i < len(polygons) and polygons[i] is not None:
            polygon = polygons[i].astype(np.int32)

        distance_cm = estimate_distance_cm(label, [x, y, w, h], focal_length_px) if estimate_distance else None
        detections.append(
            {
                "label": label,
                "score": float(score),
                "box": [x, y, w, h],
                "rect": [int(x), int(y), int(x + w), int(y + h)],
                "distance_cm": distance_cm,
                "polygon": polygon,
                "alert_level": "safe",
                "color": ALERT_COLORS["safe"],
                "alert_reason": None,
                "motion_vector": None,
            }
        )

    return sorted(detections, key=lambda item: (item["box"][0], item["box"][1]))


def draw_detections(frame, detections):
    overlay = frame.copy()
    has_mask = False
    for detection in detections:
        polygon = detection.get("polygon")
        if polygon is not None and len(polygon) >= 3:
            polygon = np.asarray(polygon, dtype=np.int32)
            has_mask = True
            cv2.fillPoly(overlay, [polygon], detection.get("color", ALERT_COLORS["safe"]))

    if has_mask:
        cv2.addWeighted(overlay, 0.28, frame, 0.72, 0.0, frame)

    for detection in detections:
        x1, y1, x2, y2 = detection["rect"]
        label = detection["label"]
        if detection.get("track_id") is not None:
            label = f"{label}#{detection['track_id']}"
        if detection.get("alert_level") == "danger":
            label = f"RED {label}"
        elif detection.get("alert_level") == "caution":
            label = f"YELLOW {label}"
        text = f"{label} {detection['score']:.2f}"
        if detection["distance_cm"] is not None:
            text += f" ~{detection['distance_cm']:.0f}cm"
        if detection.get("alert_reason") == "approaching camera":
            text += " approach"
        elif detection.get("alert_reason") == "near camera":
            text += " near"
        polygon = detection.get("polygon")
        color = detection.get("color", ALERT_COLORS["safe"])
        if polygon is not None and len(polygon) >= 3:
            polygon = np.asarray(polygon, dtype=np.int32)
            cv2.polylines(frame, [polygon], True, color, 2)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        motion_vector = detection.get("motion_vector")
        if motion_vector is not None:
            vx, vy = motion_vector
            speed = float(np.hypot(vx, vy))
            if speed >= 18.0:
                cx = int(round((x1 + x2) / 2.0))
                cy = int(round((y1 + y2) / 2.0))
                arrow_len = min(42.0, max(16.0, speed * 0.12))
                end_x = int(round(cx + (vx / speed) * arrow_len))
                end_y = int(round(cy + (vy / speed) * arrow_len))
                cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), color, 2, tipLength=0.28)
        cv2.putText(frame, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def summarize_counts(detections, max_labels=4):
    if not detections:
        return "Objects: 0"

    counts = defaultdict(int)
    for detection in detections:
        counts[detection["label"]] += 1

    labels = []
    for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:max_labels]:
        labels.append(f"{label}:{count}")
    extra = "" if len(counts) <= max_labels else f" +{len(counts) - max_labels}"
    return f"Objects: {len(detections)} | " + ", ".join(labels) + extra


def box_center(box):
    x, y, w, h = box
    return x + (w / 2.0), y + (h / 2.0)


def box_diagonal(box):
    return float(np.hypot(box[2], box[3]))


def bbox_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def compute_approach_metrics(history):
    if len(history) < 2:
        return 1.0, 0.0, 1.0

    oldest = history[0]
    newest = history[-1]
    area_ratio = max(1.0, newest["area"]) / max(1.0, oldest["area"])
    recent_growth = max(1.0, newest["area"]) / max(1.0, history[-2]["area"])

    positive_steps = 0
    for previous, current in zip(history, history[1:]):
        previous_area = max(1.0, previous["area"])
        step_ratio = current["area"] / previous_area
        if step_ratio > 1.015:
            positive_steps += 1

    step_count = max(1, len(history) - 1)
    growth_consistency = positive_steps / float(step_count)
    return area_ratio, growth_consistency, recent_growth


def update_tracks(detections, tracks, next_track_id, now, max_age, iou_threshold):
    stale_ids = [
        track_id for track_id, track in tracks.items()
        if now - track["last_seen"] > max_age
    ]
    for track_id in stale_ids:
        tracks.pop(track_id, None)

    matched_track_ids = set()
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        best_track_id = None
        best_score = -1.0
        center = box_center(detection["box"])
        area = detection["box"][2] * detection["box"][3]
        for track_id, track in tracks.items():
            if track_id in matched_track_ids or track["label"] != detection["label"]:
                continue

            dt = max(1e-3, now - track["last_seen"])
            vx, vy = track.get("velocity", (0.0, 0.0))
            predicted_center = (
                track["center"][0] + (vx * dt),
                track["center"][1] + (vy * dt),
            )
            center_distance = float(np.hypot(center[0] - predicted_center[0], center[1] - predicted_center[1]))
            max_center_distance = max(
                45.0,
                1.4 * max(box_diagonal(detection["box"]), box_diagonal(track["box"])),
            )

            iou = bbox_iou(detection["box"], track["box"])
            if iou < iou_threshold and center_distance > max_center_distance:
                continue

            proximity_score = max(0.0, 1.0 - (center_distance / max_center_distance))
            score = (1.5 * iou) + proximity_score
            if score > best_score:
                best_score = score
                best_track_id = track_id

        if best_track_id is None:
            best_track_id = next_track_id
            next_track_id += 1
            velocity = (0.0, 0.0)
            area_rate = 0.0
            history = [{"time": now, "center": center, "area": area}]
            area_ratio = 1.0
            growth_consistency = 0.0
            approach_score = 0.0
            sample_count = 1
            first_seen = now
            alert_until = 0.0
            held_alert_level = "safe"
            held_alert_reason = None
        else:
            previous = tracks[best_track_id]
            history = previous.get("history", []) + [{"time": now, "center": center, "area": area}]
            history = history[-6:]
            oldest = history[0]
            newest = history[-1]
            history_dt = max(1e-3, newest["time"] - oldest["time"])
            raw_vx = (newest["center"][0] - oldest["center"][0]) / history_dt
            raw_vy = (newest["center"][1] - oldest["center"][1]) / history_dt
            prev_vx, prev_vy = previous.get("velocity", (0.0, 0.0))
            velocity = (
                (0.6 * prev_vx) + (0.4 * raw_vx),
                (0.6 * prev_vy) + (0.4 * raw_vy),
            )
            oldest_area = max(1.0, oldest["area"])
            raw_area_rate = (newest["area"] - oldest_area) / oldest_area
            area_rate = (0.6 * previous.get("area_rate", 0.0)) + (0.4 * raw_area_rate)
            area_ratio, growth_consistency, recent_growth = compute_approach_metrics(history)
            raw_approach_score = (
                max(0.0, area_ratio - 1.0)
                + (0.6 * max(0.0, recent_growth - 1.0))
                + (0.35 * max(0.0, area_rate))
                + (0.12 * growth_consistency)
            )
            approach_score = (0.35 * previous.get("approach_score", 0.0)) + (0.65 * raw_approach_score)
            sample_count = previous.get("sample_count", 1) + 1
            first_seen = previous.get("first_seen", now)
            alert_until = previous.get("alert_until", 0.0)
            held_alert_level = previous.get("held_alert_level", "safe")
            held_alert_reason = previous.get("held_alert_reason")

        detection["track_id"] = best_track_id
        tracks[best_track_id] = {
            "label": detection["label"],
            "box": detection["box"][:],
            "center": center,
            "area": area,
            "velocity": velocity,
            "area_rate": area_rate,
            "area_ratio": area_ratio,
            "growth_consistency": growth_consistency,
            "approach_score": approach_score,
            "sample_count": sample_count,
            "first_seen": first_seen,
            "history": history,
            "alert_until": alert_until,
            "held_alert_level": held_alert_level,
            "held_alert_reason": held_alert_reason,
            "last_seen": now,
        }
        matched_track_ids.add(best_track_id)

    return next_track_id


def set_alert_level(detection, level, reason=None):
    if ALERT_PRIORITY[level] > ALERT_PRIORITY.get(detection.get("alert_level", "safe"), 0):
        detection["alert_level"] = level
        detection["color"] = ALERT_COLORS[level]
        detection["alert_reason"] = reason
    elif level == detection.get("alert_level") and reason:
        current_reason = detection.get("alert_reason")
        if ALERT_REASON_PRIORITY.get(reason, 0) >= ALERT_REASON_PRIORITY.get(current_reason, 0):
            detection["alert_reason"] = reason


def hold_track_alert(track, level, reason, now, hold_seconds):
    current_level = track.get("held_alert_level", "safe")
    current_until = track.get("alert_until", 0.0)

    if ALERT_PRIORITY[level] > ALERT_PRIORITY.get(current_level, 0) or current_until < now:
        track["held_alert_level"] = level
        track["held_alert_reason"] = reason
        track["alert_until"] = now + hold_seconds
    elif level == current_level:
        if reason:
            track["held_alert_reason"] = reason
        track["alert_until"] = max(current_until, now + hold_seconds)


def apply_track_alert(detection, track, level, reason, now, hold_seconds):
    set_alert_level(detection, level, reason)
    hold_track_alert(track, level, reason, now, hold_seconds)


def apply_held_track_alert(detection, track, now):
    if track.get("alert_until", 0.0) > now:
        held_level = track.get("held_alert_level", "safe")
        if held_level != "safe":
            set_alert_level(detection, held_level, track.get("held_alert_reason"))


def normalize_angle_delta(angle_deg):
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return abs(angle_deg)


def compute_erratic_motion_metrics(history):
    if len(history) < 4:
        return 0, 0

    motion_vectors = []
    x_sign_changes = 0
    last_x_sign = None

    for previous, current in zip(history, history[1:]):
        dx = current["center"][0] - previous["center"][0]
        dy = current["center"][1] - previous["center"][1]
        distance = float(np.hypot(dx, dy))
        if distance < 10.0:
            continue

        angle_deg = math.degrees(math.atan2(dy, dx))
        motion_vectors.append((dx, dy, distance, angle_deg))

        if abs(dx) >= 10.0:
            current_x_sign = 1 if dx > 0 else -1
            if last_x_sign is not None and current_x_sign != last_x_sign:
                x_sign_changes += 1
            last_x_sign = current_x_sign

    if len(motion_vectors) < 3:
        return 0, x_sign_changes

    direction_changes = 0
    for previous, current in zip(motion_vectors, motion_vectors[1:]):
        if normalize_angle_delta(current[3] - previous[3]) >= 45.0:
            direction_changes += 1

    return direction_changes, x_sign_changes


def assign_motion_alerts(
    detections,
    tracks,
    frame_shape,
    now,
    alert_hold,
    min_track_samples,
    approach_score_threshold,
    near_box_area,
    near_box_height,
    near_distance_cm,
    danger_labels,
):
    for detection in detections:
        detection["alert_level"] = "safe"
        detection["color"] = ALERT_COLORS["safe"]
        detection["alert_reason"] = None
        detection["motion_vector"] = None

    person_detections = [d for d in detections if d["label"] == "person" and d.get("track_id") is not None]
    frame_height = float(frame_shape[0])
    frame_diag = float(np.hypot(frame_shape[0], frame_shape[1]))
    frame_area = float(frame_shape[0] * frame_shape[1])
    person_alerts = {}

    for detection in detections:
        track_id = detection.get("track_id")
        if track_id is None:
            continue

        track = tracks.get(track_id)
        if not track:
            continue

        vx, vy = track.get("velocity", (0.0, 0.0))
        speed = float(np.hypot(vx, vy))
        area_rate = track.get("area_rate", 0.0)
        box_area = float(track.get("area", detection["box"][2] * detection["box"][3]))
        relative_box_area = box_area / max(1.0, frame_area)
        relative_box_height = detection["box"][3] / max(1.0, frame_height)
        distance_cm = detection.get("distance_cm")
        area_ratio = track.get("area_ratio", 1.0)
        growth_consistency = track.get("growth_consistency", 0.0)
        approach_score = track.get("approach_score", 0.0)
        sample_count = track.get("sample_count", 1)
        history = track.get("history", [])
        direction_changes, x_sign_changes = compute_erratic_motion_metrics(history)
        detection["motion_vector"] = (vx, vy)
        apply_held_track_alert(detection, track, now)

        near_object = (
            relative_box_area >= near_box_area
            or relative_box_height >= near_box_height
            or (distance_cm is not None and distance_cm <= near_distance_cm)
        )

        fast_growth = area_ratio >= 1.05 and growth_consistency >= 0.34
        very_fast_growth = area_ratio >= 1.08 or (relative_box_area >= 0.01 and area_rate > 0.03)
        camera_approaching = sample_count >= min_track_samples and (
            (approach_score >= approach_score_threshold and growth_consistency >= 0.34)
            or fast_growth
            or very_fast_growth
        )
        dangerous_object = detection["label"].lower() in danger_labels
        erratic_person = (
            detection["label"] == "person"
            and sample_count >= max(4, min_track_samples + 1)
            and speed >= 10.0
            and (direction_changes >= 2 or x_sign_changes >= 2)
        )

        if dangerous_object:
            apply_track_alert(detection, track, "caution", "dangerous object", now, alert_hold)

        if erratic_person:
            erratic_level = "danger" if near_object or camera_approaching else "caution"
            apply_track_alert(detection, track, erratic_level, "erratic movement", now, alert_hold)

        if near_object:
            apply_track_alert(detection, track, "danger", "near camera", now, alert_hold)

        if camera_approaching:
            apply_track_alert(detection, track, "danger", "approaching camera", now, alert_hold)

        if detection["label"] == "person":
            continue

        if not person_detections:
            if not camera_approaching and speed >= 22.0 and abs(vx) > abs(vy) * 1.10:
                apply_track_alert(detection, track, "caution", "moving sideways", now, alert_hold)
            continue

        if speed < 22.0:
            continue

        obj_center = track["center"]
        nearest_person = None
        nearest_distance = float("inf")
        for person in person_detections:
            person_center = box_center(person["box"])
            distance = float(np.hypot(person_center[0] - obj_center[0], person_center[1] - obj_center[1]))
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_person = person

        if nearest_person is None or nearest_distance <= 1.0:
            continue

        person_track = tracks.get(nearest_person["track_id"], {})
        pvx, pvy = person_track.get("velocity", (0.0, 0.0))
        to_person_x = box_center(nearest_person["box"])[0] - obj_center[0]
        to_person_y = box_center(nearest_person["box"])[1] - obj_center[1]
        dist_norm = max(1.0, float(np.hypot(to_person_x, to_person_y)))
        ux, uy = to_person_x / dist_norm, to_person_y / dist_norm
        rel_vx = vx - pvx
        rel_vy = vy - pvy
        toward = (rel_vx * ux) + (rel_vy * uy)
        lateral = abs((rel_vx * uy) - (rel_vy * ux))
        person_proximity_ok = nearest_distance < (0.85 * frame_diag)

        if dangerous_object and person_proximity_ok and nearest_distance < (0.45 * frame_diag):
            apply_track_alert(detection, track, "danger", "dangerous object near person", now, alert_hold)
            existing = person_alerts.get(nearest_person["track_id"], ("safe", None))
            if ALERT_PRIORITY["danger"] >= ALERT_PRIORITY[existing[0]]:
                person_alerts[nearest_person["track_id"]] = ("danger", "dangerous object near person")

        if person_proximity_ok and toward > 22.0 and toward >= (0.60 * lateral):
            apply_track_alert(detection, track, "danger", "toward person", now, alert_hold)
            existing = person_alerts.get(nearest_person["track_id"], ("safe", None))
            if ALERT_PRIORITY["danger"] >= ALERT_PRIORITY[existing[0]]:
                person_alerts[nearest_person["track_id"]] = ("danger", "threat nearby")
        elif lateral > 22.0 and lateral > toward:
            apply_track_alert(detection, track, "caution", "moving sideways", now, alert_hold)
            existing = person_alerts.get(nearest_person["track_id"], ("safe", None))
            if ALERT_PRIORITY["caution"] > ALERT_PRIORITY[existing[0]]:
                person_alerts[nearest_person["track_id"]] = ("caution", "near moving object")
        elif person_proximity_ok and area_rate > 0.06 and toward > 6.0:
            apply_track_alert(detection, track, "danger", "toward person", now, alert_hold)
            existing = person_alerts.get(nearest_person["track_id"], ("safe", None))
            if ALERT_PRIORITY["danger"] >= ALERT_PRIORITY[existing[0]]:
                person_alerts[nearest_person["track_id"]] = ("danger", "threat nearby")

    for person in person_detections:
        person_track = tracks.get(person["track_id"])
        if not person_track:
            continue
        level, reason = person_alerts.get(person["track_id"], (None, None))
        if level:
            apply_track_alert(person, person_track, level, reason, now, alert_hold)
        else:
            apply_held_track_alert(person, person_track, now)


def summarize_alert_state(detections):
    highest = "safe"
    for detection in detections:
        level = detection.get("alert_level", "safe")
        if ALERT_PRIORITY[level] > ALERT_PRIORITY[highest]:
            highest = level
    return highest


def summarize_alert_state_text(highest):
    if highest == "danger":
        return "ALERT: RED", ALERT_COLORS["danger"]
    if highest == "caution":
        return "ALERT: YELLOW", ALERT_COLORS["caution"]
    return "ALERT: CLEAR", ALERT_COLORS["safe"]


def summarize_detections(detections):
    if not detections:
        return "none"

    parts = []
    for detection in detections:
        label = detection["label"]
        if detection.get("track_id") is not None:
            label = f"{label}#{detection['track_id']}"
        item = f"{label} {detection['score']:.2f}"
        if detection.get("alert_level") == "danger":
            item = f"RED {item}"
        elif detection.get("alert_level") == "caution":
            item = f"YELLOW {item}"
        if detection.get("alert_reason"):
            item += f" [{detection['alert_reason']}]"
        if detection["distance_cm"] is not None:
            item += f" ~{detection['distance_cm']:.0f}cm"
        parts.append(item)
    return ", ".join(parts)


def focus_detections(detections):
    return [
        detection
        for detection in detections
        if detection.get("alert_level") == "danger"
        and detection.get("alert_reason") in FOCUS_ALERT_REASONS
    ]


def is_shape_mismatch_error(exc):
    msg = str(exc)
    return "reshape_layer.cpp" in msg or "computeShapeByReshapeMask" in msg


def infer_frame(net, frame, size, conf_thres, iou_thres, max_det):
    inp, scale, dw, dh = letterbox(frame, size)
    blob = cv2.dnn.blobFromImage(inp, scalefactor=1 / 255.0, size=(size, size), swapRB=True, crop=False)
    net.setInput(blob)
    out = net.forward()

    if out.ndim == 3:
        pred = out[0]
    else:
        pred = out.reshape(-1, out.shape[-1])

    # Normalize common ONNX output layouts to NxC.
    # Examples:
    # - YOLOv5: (1, 25200, 85) -> (25200, 85)
    # - YOLOv8: (1, 84, 8400)  -> (8400, 84)
    if pred.ndim == 2 and pred.shape[0] < pred.shape[1] and pred.shape[0] <= 128:
        pred = pred.T

    boxes, scores, class_ids = parse_yolo_output(pred, conf_thres)
    nms = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)
    indices = np.array(nms).reshape(-1).tolist() if len(nms) else []
    indices = sorted(indices, key=lambda idx: scores[idx], reverse=True)[:max_det]

    mapped_boxes = []
    for x, y, w, h in boxes:
        x = (x - dw) / scale
        y = (y - dh) / scale
        w = w / scale
        h = h / scale
        x = max(0, min(x, frame.shape[1] - 1))
        y = max(0, min(y, frame.shape[0] - 1))
        w = max(1, min(w, frame.shape[1] - x))
        h = max(1, min(h, frame.shape[0] - y))
        mapped_boxes.append([x, y, w, h])

    return indices, mapped_boxes, scores, class_ids


def find_ultralytics_python():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        sys.executable,
        os.path.join(script_dir, "venv311", "bin", "python"),
        os.path.join(script_dir, "venv", "bin", "python"),
        os.path.join(script_dir, "yoloenv", "bin", "python"),
    ]
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen or not os.path.exists(candidate):
            continue
        seen.add(candidate)
        probe = subprocess.run(
            [candidate, "-c", "from ultralytics import YOLO; print('ok')"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip() == "ok":
            return candidate
    return None


def read_exact(stream, size):
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            return None if not chunks else bytes(chunks)
        chunks.extend(chunk)
    return bytes(chunks)


def resize_for_inference(frame, target_long_side):
    if target_long_side is None or target_long_side <= 0:
        return frame, 1.0, 1.0

    height, width = frame.shape[:2]
    current_long_side = max(height, width)
    if current_long_side <= target_long_side:
        return frame, 1.0, 1.0

    scale = target_long_side / float(current_long_side)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    return resized, width / float(resized_width), height / float(resized_height)


def rescale_detections(detections, scale_x, scale_y):
    if abs(scale_x - 1.0) < 1e-6 and abs(scale_y - 1.0) < 1e-6:
        return detections

    for detection in detections:
        x, y, w, h = detection["box"]
        detection["box"] = [x * scale_x, y * scale_y, w * scale_x, h * scale_y]

        x1, y1, x2, y2 = detection["rect"]
        detection["rect"] = [
            int(round(x1 * scale_x)),
            int(round(y1 * scale_y)),
            int(round(x2 * scale_x)),
            int(round(y2 * scale_y)),
        ]

        polygon = detection.get("polygon")
        if polygon:
            detection["polygon"] = [
                [int(round(px * scale_x)), int(round(py * scale_y))]
                for px, py in polygon
            ]

    return detections


def offset_detections(detections, offset_x, offset_y):
    for detection in detections:
        x, y, w, h = detection["box"]
        detection["box"] = [x + offset_x, y + offset_y, w, h]

        x1, y1, x2, y2 = detection["rect"]
        detection["rect"] = [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y]

        polygon = detection.get("polygon")
        if polygon:
            detection["polygon"] = [[px + offset_x, py + offset_y] for px, py in polygon]
    return detections


def extract_detail_tile(frame, grid_size, tile_index, overlap, zoom=1.0):
    if grid_size <= 1:
        return frame, 0, 0

    height, width = frame.shape[:2]
    row = tile_index // grid_size
    col = tile_index % grid_size

    base_w = width / float(grid_size)
    base_h = height / float(grid_size)
    zoom = max(1.0, float(zoom))
    tile_w = (base_w * (1.0 + (2.0 * overlap))) / zoom
    tile_h = (base_h * (1.0 + (2.0 * overlap))) / zoom
    center_x = (col + 0.5) * base_w
    center_y = (row + 0.5) * base_h

    x1 = max(0, int(round(center_x - (tile_w / 2.0))))
    y1 = max(0, int(round(center_y - (tile_h / 2.0))))
    x2 = min(width, int(round(center_x + (tile_w / 2.0))))
    y2 = min(height, int(round(center_y + (tile_h / 2.0))))
    return frame[y1:y2, x1:x2], x1, y1


def build_detail_scan_order(grid_size):
    if grid_size <= 1:
        return [0]

    center = (grid_size - 1) / 2.0
    cells = []
    for row in range(grid_size):
        for col in range(grid_size):
            distance = abs(row - center) + abs(col - center)
            diagonal_bias = abs(abs(row - center) - abs(col - center))
            cells.append((distance, diagonal_bias, row, col))
    cells.sort()
    return [(row * grid_size) + col for _, _, row, col in cells]


def merge_detections(primary, extras, iou_threshold):
    merged = [dict(detection) for detection in primary]
    for extra in sorted(extras, key=lambda item: item["score"], reverse=True):
        duplicate = False
        for current in merged:
            if current["label"] != extra["label"]:
                continue
            if bbox_iou(current["box"], extra["box"]) >= iou_threshold:
                duplicate = True
                if extra["score"] > current["score"]:
                    current.update(extra)
                break
        if not duplicate:
            merged.append(dict(extra))
    return sorted(merged, key=lambda item: item["score"], reverse=True)


def run_ultralytics(args, danger_motor=None, remote_workflow=None):
    compatible_python = find_ultralytics_python()
    if compatible_python is None:
        raise RuntimeError(
            "Could not find a Python interpreter that can import Ultralytics on this machine."
        )

    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ultralytics_seg_worker.py")
    if not os.path.isfile(worker_path):
        raise FileNotFoundError(f"Segmentation worker not found: {worker_path}")

    worker_process = subprocess.Popen(
        [
            compatible_python,
            worker_path,
            "--model",
            args.model,
            "--size",
            str(args.size),
            "--conf",
            str(args.conf),
            "--iou",
            str(args.iou),
            "--max-det",
            str(args.max_det),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    def request_detections(frame, infer_size=None):
        if worker_process.stdin is None or worker_process.stdout is None:
            raise RuntimeError("Segmentation worker pipes are not available.")

        infer_size = infer_size or args.size
        infer_frame, scale_x, scale_y = resize_for_inference(frame, infer_size)
        height, width = infer_frame.shape[:2]
        payload = infer_frame.tobytes()
        worker_process.stdin.write(struct.pack(">III", height, width, len(payload)))
        worker_process.stdin.write(payload)
        worker_process.stdin.flush()

        header = read_exact(worker_process.stdout, 4)
        if header is None or len(header) < 4:
            raise RuntimeError("Segmentation worker exited unexpectedly.")
        body_size = struct.unpack(">I", header)[0]
        body = read_exact(worker_process.stdout, body_size)
        if body is None or len(body) < body_size:
            raise RuntimeError("Segmentation worker returned an incomplete response.")

        response = json.loads(body.decode("utf-8"))
        detections = response.get("detections", [])
        detections = rescale_detections(detections, scale_x, scale_y)
        for detection in detections:
            if args.estimate_distance:
                detection["distance_cm"] = estimate_distance_cm(
                    detection["label"], detection["box"], args.focal_length_px
                )
            else:
                detection["distance_cm"] = None
        return detections

    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (args.width, args.height), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()

    shared = {
        "frame": None,
        "frame_id": 0,
        "detections": [],
        "infer_ms": 0.0,
        "result_id": 0,
        "error": None,
    }
    state_lock = threading.Lock()
    stop_event = threading.Event()

    def inference_worker():
        last_frame_id = -1
        detail_cache = {}
        detail_index = 0
        next_detail_at = 0.0
        detail_scan_order = build_detail_scan_order(args.detail_tiles)

        while not stop_event.is_set():
            with state_lock:
                frame_id = shared["frame_id"]
                latest_frame = None if shared["frame"] is None else shared["frame"].copy()

            if latest_frame is None or frame_id == last_frame_id:
                time.sleep(0.005)
                continue

            started = time.time()
            try:
                detections = request_detections(latest_frame)
                now = time.time()
                if args.detail_tiles > 1 and now >= next_detail_at:
                    burst_count = max(1, args.detail_burst)
                    for _ in range(burst_count):
                        ordered_tile_index = detail_scan_order[detail_index % len(detail_scan_order)]
                        tile_frame, offset_x, offset_y = extract_detail_tile(
                            latest_frame,
                            args.detail_tiles,
                            ordered_tile_index,
                            args.detail_overlap,
                            args.detail_zoom,
                        )
                        detail_detections = request_detections(tile_frame, args.detail_size)
                        offset_detections(detail_detections, offset_x, offset_y)
                        detail_cache[ordered_tile_index] = {"time": now, "detections": detail_detections}
                        detail_index = (detail_index + 1) % len(detail_scan_order)
                    next_detail_at = now + args.detail_interval

                cache_keep_seconds = max(
                    args.detail_interval * args.detail_tiles * args.detail_tiles,
                    1.0,
                )
                detail_extras = []
                for key, cached in list(detail_cache.items()):
                    if now - cached["time"] > cache_keep_seconds:
                        detail_cache.pop(key, None)
                        continue
                    detail_extras.extend(cached["detections"])

                detections = merge_detections(detections, detail_extras, max(args.track_iou, 0.35))[: args.max_det]
            except Exception as exc:
                with state_lock:
                    shared["error"] = exc
                stop_event.set()
                return

            infer_ms = (time.time() - started) * 1000.0
            with state_lock:
                shared["detections"] = detections
                shared["infer_ms"] = infer_ms
                shared["result_id"] += 1
                shared["error"] = None
            last_frame_id = frame_id

    worker_thread = threading.Thread(target=inference_worker, daemon=True)
    worker_thread.start()

    prev_display = time.time()
    next_event_at = time.time() + args.event_interval
    tracks = {}
    next_track_id = 1
    last_result_id = -1
    displayed_detections = []
    try:
        while True:
            raw_frame = picam2.capture_array()

            with state_lock:
                shared["frame"] = raw_frame
                shared["frame_id"] += 1
                result_id = shared["result_id"]
                detections = [dict(item) for item in shared["detections"]] if result_id != last_result_id else None
                infer_ms = shared["infer_ms"]
                error = shared["error"]

            if error is not None:
                raise error

            now = time.time()
            if detections is not None:
                next_track_id = update_tracks(
                    detections, tracks, next_track_id, now, args.track_max_age, args.track_iou
                )
                assign_motion_alerts(
                    detections,
                    tracks,
                    raw_frame.shape,
                    now,
                    args.alert_hold,
                    args.min_track_samples,
                    args.approach_score_threshold,
                    args.near_box_area,
                    args.near_box_height,
                    args.near_distance_cm,
                    args.danger_labels,
                )
                displayed_detections = focus_detections(detections)
                last_result_id = result_id

            frame = raw_frame.copy()
            draw_detections(frame, displayed_detections)

            display_fps = 1.0 / max(1e-6, now - prev_display)
            prev_display = now
            detect_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
            cv2.putText(frame, f"Display FPS: {display_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Detect FPS: {detect_fps:.1f} seg@{args.size}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 200, 0),
                2,
            )
            cv2.putText(
                frame,
                summarize_counts(displayed_detections),
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 230, 120),
                2,
            )
            cv2.putText(
                frame,
                f"Detail: {args.detail_tiles}x{args.detail_tiles}/{args.detail_burst} @{args.detail_size} z{args.detail_zoom:.2f}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 220, 255),
                2,
            )
            highest_alert = summarize_alert_state(displayed_detections)
            if danger_motor is not None:
                danger_motor.set_active(highest_alert == "danger")
            alert_text, alert_color = summarize_alert_state_text(highest_alert)
            cv2.putText(
                frame,
                alert_text,
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                alert_color,
                2,
            )
            if remote_workflow is not None:
                remote_workflow.update_frame(
                    frame,
                    status_text=alert_text,
                    detail_text=summarize_detections(displayed_detections),
                )
                if highest_alert == "danger":
                    remote_workflow.trigger_alert(displayed_detections, frame)

            if now >= next_event_at:
                timestamp = time.strftime("%H:%M:%S")
                print(f"[{timestamp}] {summarize_detections(displayed_detections)}", flush=True)
                next_event_at = now + args.event_interval

            cv2.imshow("YOLO Segmentation (press q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if remote_workflow is not None:
            remote_workflow.close()
        if danger_motor is not None:
            danger_motor.set_active(False)
        stop_event.set()
        worker_thread.join(timeout=1.0)
        if worker_process.stdin is not None:
            worker_process.stdin.close()
        if worker_process.stdout is not None:
            worker_process.stdout.close()
        if worker_process.poll() is None:
            worker_process.terminate()
            try:
                worker_process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                worker_process.kill()
        picam2.stop()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    args.danger_labels = parse_label_set(args.danger_labels)
    if args.size is None:
        args.size = 320 if args.model.endswith(".pt") else 640
    if args.detail_size is None:
        args.detail_size = max(args.size, 448 if args.model.endswith(".pt") else args.size)
    else:
        args.detail_size = max(args.detail_size, args.size)
    if args.model.endswith(".pt") and args.width == 640 and args.height == 480:
        args.width, args.height = 960, 540

    danger_motor = DangerMotor(args.danger_motor_pin, args.danger_motor_active_low)
    remote_workflow = build_remote_workflow(args)
    if "gun" in args.danger_labels and "gun" not in COCO80:
        print(
            "WARNING: the bundled COCO model can detect knife/scissors/baseball bat, "
            "but it does not have a native 'gun' class. A custom weapon model is needed for gun detection.",
            file=sys.stderr,
            flush=True,
        )

    try:
        if args.model.endswith(".pt"):
            run_ultralytics(args, danger_motor, remote_workflow)
            return

        if not os.path.isfile(args.model):
            raise FileNotFoundError(
                f"Model file not found: {args.model}\n"
                "Download a YOLO ONNX file (example: yolov5n.onnx) into this folder, "
                "or pass the correct path with --model."
            )

        net = cv2.dnn.readNet(args.model)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        picam2 = Picamera2()
        config = picam2.create_preview_configuration(main={"size": (args.width, args.height), "format": "RGB888"})
        picam2.configure(config)
        picam2.start()

        shared = {
            "frame": None,
            "frame_id": 0,
            "indices": [],
            "boxes": [],
            "scores": [],
            "class_ids": [],
            "infer_ms": 0.0,
            "infer_size": args.size,
            "result_id": 0,
            "error": None,
        }
        state_lock = threading.Lock()
        stop_event = threading.Event()

        def inference_worker():
            infer_size = args.size
            last_frame_id = -1

            while not stop_event.is_set():
                with state_lock:
                    frame_id = shared["frame_id"]
                    latest_frame = None if shared["frame"] is None else shared["frame"].copy()

                if latest_frame is None or frame_id == last_frame_id:
                    time.sleep(0.005)
                    continue

                started = time.time()
                try:
                    indices, boxes, scores, class_ids = infer_frame(
                        net, latest_frame, infer_size, args.conf, args.iou, args.max_det
                    )
                except cv2.error as exc:
                    if is_shape_mismatch_error(exc) and infer_size != 640:
                        print(
                            f"Model export does not support --size {infer_size}; falling back to 640 for compatibility."
                        )
                        infer_size = 640
                        with state_lock:
                            shared["infer_size"] = infer_size
                        continue

                    with state_lock:
                        shared["error"] = RuntimeError(
                            "Model/OpenCV shape mismatch during inference.\n"
                            "This ONNX file is likely exported for a fixed input size (commonly 640x640).\n"
                            "Run with: --size 640\n"
                            "If it still fails, use an OpenCV-compatible ONNX export."
                        ) if is_shape_mismatch_error(exc) else exc
                    stop_event.set()
                    return
                except Exception as exc:
                    with state_lock:
                        shared["error"] = exc
                    stop_event.set()
                    return

                infer_ms = (time.time() - started) * 1000.0
                with state_lock:
                    shared["indices"] = indices
                    shared["boxes"] = boxes
                    shared["scores"] = scores
                    shared["class_ids"] = class_ids
                    shared["infer_ms"] = infer_ms
                    shared["infer_size"] = infer_size
                    shared["result_id"] += 1
                    shared["error"] = None
                last_frame_id = frame_id

        worker = threading.Thread(target=inference_worker, daemon=True)
        worker.start()

        prev_display = time.time()
        next_event_at = time.time() + args.event_interval
        tracks = {}
        next_track_id = 1
        last_result_id = -1
        displayed_detections = []
        try:
            while True:
                frame = picam2.capture_array()

                with state_lock:
                    shared["frame"] = frame.copy()
                    shared["frame_id"] += 1
                    error = shared["error"]
                    result_id = shared["result_id"]
                    indices = shared["indices"][:] if result_id != last_result_id else None
                    boxes = [box[:] for box in shared["boxes"]] if result_id != last_result_id else None
                    scores = shared["scores"][:] if result_id != last_result_id else None
                    class_ids = shared["class_ids"][:] if result_id != last_result_id else None
                    infer_ms = shared["infer_ms"]
                    infer_size = shared["infer_size"]

                if error is not None:
                    raise error

                now = time.time()
                if indices is not None:
                    detections = build_detection_records(
                        indices,
                        boxes,
                        scores,
                        class_ids,
                        args.estimate_distance,
                        args.focal_length_px,
                    )
                    next_track_id = update_tracks(
                        detections, tracks, next_track_id, now, args.track_max_age, args.track_iou
                    )
                    assign_motion_alerts(
                        detections,
                        tracks,
                        frame.shape,
                        now,
                        args.alert_hold,
                        args.min_track_samples,
                        args.approach_score_threshold,
                        args.near_box_area,
                        args.near_box_height,
                        args.near_distance_cm,
                        args.danger_labels,
                    )
                    displayed_detections = focus_detections(detections)
                    last_result_id = result_id

                draw_detections(frame, displayed_detections)

                display_fps = 1.0 / max(1e-6, now - prev_display)
                prev_display = now
                detect_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
                cv2.putText(frame, f"Display FPS: {display_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"Detect FPS: {detect_fps:.1f} @ {infer_size}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 200, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    summarize_counts(displayed_detections),
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 230, 120),
                    2,
                )
                highest_alert = summarize_alert_state(displayed_detections)
                danger_motor.set_active(highest_alert == "danger")
                alert_text, alert_color = summarize_alert_state_text(highest_alert)
                cv2.putText(
                    frame,
                    alert_text,
                    (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    alert_color,
                    2,
                )
                if remote_workflow is not None:
                    remote_workflow.update_frame(
                        frame,
                        status_text=alert_text,
                        detail_text=summarize_detections(displayed_detections),
                    )
                    if highest_alert == "danger":
                        remote_workflow.trigger_alert(displayed_detections, frame)

                if now >= next_event_at:
                    timestamp = time.strftime("%H:%M:%S")
                    print(f"[{timestamp}] {summarize_detections(displayed_detections)}", flush=True)
                    next_event_at = now + args.event_interval

                cv2.imshow("YOLO ONNX Detection (press q to quit)", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            if remote_workflow is not None:
                remote_workflow.close()
            danger_motor.set_active(False)
            stop_event.set()
            worker.join(timeout=1.0)
            picam2.stop()
            cv2.destroyAllWindows()
    finally:
        danger_motor.close()


if __name__ == "__main__":
    main()
