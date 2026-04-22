import numpy as np
from PIL import Image
from ultralytics import YOLO

# 80 COCO class colors — deterministic per class index
_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def _color(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[int(class_id) % len(_PALETTE)]


def load_model(model_name: str = "yolov8n.pt") -> YOLO:
    return YOLO(model_name)


def detect_objects(model: YOLO, image: Image.Image, confidence_threshold: float = 0.25):
    img_array = np.array(image.convert("RGB"))
    results = model(img_array, conf=confidence_threshold, verbose=False)
    return results


def draw_detections(image: Image.Image, results) -> np.ndarray:
    import cv2

    img = np.array(image.convert("RGB"))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{result.names[cls_id]} {conf:.0%}"
            color = _color(cls_id)
            bgr = (color[2], color[1], color[0])

            cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            tag_y = max(y1, th + 6)
            cv2.rectangle(img, (x1, tag_y - th - 6), (x1 + tw + 4, tag_y), bgr, -1)
            cv2.putText(img, label, (x1 + 2, tag_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def get_summary(results) -> list[dict]:
    rows = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            rows.append({
                "Objeto": result.names[cls_id],
                "Confiança": f"{float(box.conf[0]):.1%}",
                "X1": x1, "Y1": y1, "X2": x2, "Y2": y2,
            })
    return rows


def count_objects(results) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            name = result.names[int(box.cls[0])]
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
