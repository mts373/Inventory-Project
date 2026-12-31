from pathlib import Path
import numpy as np
from ultralytics import YOLO

class ShelfDetector:
    """YOLO wrapper with explicit inference controls and useful diagnostics."""
    def __init__(self, model_path):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}. Copy your trained best.pt here.")
        self.model = YOLO(str(model_path))

    def predict(self, image: np.ndarray, confidence: float = 0.25,
                imgsz: int = 960, iou: float = 0.50, max_det: int = 1000):
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")
        result = self.model.predict(
            source=image, conf=float(confidence), imgsz=int(imgsz),
            iou=float(iou), max_det=int(max_det), agnostic_nms=True,
            verbose=False
        )[0]
        detections = []
        if result.boxes is None:
            return detections
        h, w = image.shape[:2]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            x1, x2 = sorted((max(0, min(w-1, int(round(x1)))), max(0, min(w-1, int(round(x2))))))
            y1, y2 = sorted((max(0, min(h-1, int(round(y1)))), max(0, min(h-1, int(round(y2))))))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append({
                "box": [x1, y1, x2, y2],
                "confidence": float(box.conf[0].cpu().item()),
                "class_id": int(box.cls[0].cpu().item()),
            })
        return detections
