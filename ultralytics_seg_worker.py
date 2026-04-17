import argparse
import json
import struct
import sys

import cv2
import numpy as np
from ultralytics import YOLO


def read_exact(stream, size):
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            return None if not chunks else bytes(chunks)
        chunks.extend(chunk)
    return bytes(chunks)


def simplify_polygon(points):
    if points is None or len(points) < 3:
        return None

    contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.5, 0.01 * perimeter)
    simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(simplified) < 3:
        simplified = contour.reshape(-1, 2)
    return simplified.astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description="Ultralytics segmentation worker")
    parser.add_argument("--model", required=True, help="Path to a YOLO .pt model")
    parser.add_argument("--size", type=int, default=640, help="Inference size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--max-det", type=int, default=50, help="Maximum objects to keep per frame")
    args = parser.parse_args()

    model = YOLO(args.model)
    if getattr(model, "task", None) != "segment":
        print(
            "Loaded a box-detection model. Use a segmentation model such as yolov8n-seg.pt for exact object shapes.",
            file=sys.stderr,
            flush=True,
        )

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        header = read_exact(stdin, 12)
        if header is None:
            return 0

        height, width, payload_size = struct.unpack(">III", header)
        payload = read_exact(stdin, payload_size)
        if payload is None or len(payload) < payload_size:
            return 0

        frame = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
        detections = []
        if frame is not None:
            results = model.predict(
                frame,
                imgsz=args.size,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
                verbose=False,
            )
            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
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
                        polygon = simplify_polygon(polygons[i])

                    detections.append(
                        {
                            "label": label,
                            "score": float(score),
                            "box": [x, y, w, h],
                            "rect": [int(x), int(y), int(x + w), int(y + h)],
                            "polygon": polygon,
                        }
                    )

        body = json.dumps({"detections": detections}).encode("utf-8")
        stdout.write(struct.pack(">I", len(body)))
        stdout.write(body)
        stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())
