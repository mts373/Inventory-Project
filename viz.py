import cv2
import numpy as np

def draw_results(image, detections, analysis):
    out = np.asarray(image).copy()
    for i, d in enumerate(detections, 1):
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 70), 2)
        cv2.putText(out, f"#{i} {d['confidence']:.2f}",
                    (x1, max(16, y1-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (20, 110, 40), 1, cv2.LINE_AA)
    for i, (x1, y1, x2, y2) in enumerate(analysis.get("gaps", []), 1):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 90, 255), 3)
        cv2.putText(out, f"Gap {i}", (x1, max(18, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 70, 220), 2, cv2.LINE_AA)
    return out
