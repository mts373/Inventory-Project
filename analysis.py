import numpy as np

def _cluster_rows(boxes, tolerance):
    rows = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        cy = (box[1] + box[3]) / 2
        best = None
        best_dist = float("inf")
        for row in rows:
            dist = abs(cy - row["cy"])
            if dist <= tolerance and dist < best_dist:
                best, best_dist = row, dist
        if best is None:
            rows.append({"cy": cy, "boxes": [box]})
        else:
            best["boxes"].append(box)
            best["cy"] = float(np.median([(b[1] + b[3]) / 2 for b in best["boxes"]]))
    return rows

def analyze_shelf(detections, image_shape, gap_factor=1.8):
    """
    Conservative visual gap estimate. Only detects large horizontal spaces
    between detections assigned to the same row. It does NOT infer shelf
    boundaries or guarantee physical empty-space detection.
    """
    h, w = image_shape[:2]
    boxes = [d["box"] for d in detections if len(d.get("box", [])) == 4]
    if not boxes:
        return {"object_count": 0, "gap_count": 0, "gaps": [], "rows": 0,
                "gap_area_px": 0, "note": "No objects detected."}
    heights = [max(1, b[3]-b[1]) for b in boxes]
    med_h = float(np.median(heights))
    rows = _cluster_rows(boxes, max(8.0, med_h * 0.45))
    gaps = []
    for row in rows:
        row_boxes = sorted(row["boxes"], key=lambda b: b[0])
        widths = [max(1, b[2]-b[0]) for b in row_boxes]
        typical_w = float(np.median(widths))
        # Avoid interpreting tiny spaces as gaps; clamp to image-scale minimum.
        threshold = max(typical_w * float(gap_factor), w * 0.015)
        for left, right in zip(row_boxes, row_boxes[1:]):
            gx1, gx2 = int(left[2]), int(right[0])
            gy1 = int(max(left[1], right[1]))
            gy2 = int(min(left[3], right[3]))
            if gx2 > gx1 and gy2 > gy1 and (gx2-gx1) >= threshold:
                gaps.append([gx1, gy1, gx2, gy2])
    return {
        "object_count": len(detections),
        "gap_count": len(gaps),
        "gaps": gaps,
        "rows": len(rows),
        "gap_area_px": int(sum((g[2]-g[0])*(g[3]-g[1]) for g in gaps)),
        "note": "Estimated gaps between detected boxes only; shelf-edge and fully empty-row gaps may be missed."
    }
