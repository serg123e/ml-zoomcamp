"""Shared code: facade tiles, the ONNX detector, scoring against hand-checked boxes, and the facade grammar.

A facade picture is rectified (the wall is a flat rectangle, no perspective) at 20 px per metre. Black pixels are
outside the photo. Boxes are {"c": class, "b": [x0, y0, x1, y1] in pixels, "p": confidence}.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

CLASSES = ["window", "door", "balcony", "shop", "shutter", "awning", "sign", "fence", "roof", "ignore"]
TILE, STEP = 512, 256          # the model sees 512 px tiles (25.6 m at 20 px/m), half-overlapping
PX_PER_M = 20
GROUND_FLOOR_M = 4.5           # doors and shop windows only exist this close to the street
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tiles(w: int, h: int) -> list[tuple[int, int]]:
    """top-left corners of half-overlapping TILE x TILE tiles that cover a w x h picture"""
    xs = list(range(0, max(1, w - TILE) + 1, STEP)) or [0]
    ys = list(range(0, max(1, h - TILE) + 1, STEP)) or [0]
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(max(0, x), max(0, y)) for y in ys for x in xs]


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list[dict], th: float = 0.4) -> list[dict]:
    """merge duplicates from overlapping tiles: keep the most confident box of a class"""
    keep: list[dict] = []
    for r in sorted(boxes, key=lambda r: -r["p"]):
        if all(q["c"] != r["c"] or iou(q["b"], r["b"]) < th for q in keep):
            keep.append(r)
    return keep


def photo_mask(a: np.ndarray) -> np.ndarray:
    return a.sum(2) > 30


def upper_floor_rule(boxes: list[dict], a: np.ndarray) -> int:
    """A door or a shop window above the ground floor is a glazed balcony door, i.e. a window (the labels follow this
    rule too). The street level under a box is the lowest photo row below its centre. Returns how many boxes changed."""
    photo = photo_mask(a)
    n = 0
    for r in boxes:
        if r["c"] not in ("door", "shop"):
            continue
        cx = min(a.shape[1] - 1, max(0, int((r["b"][0] + r["b"][2]) / 2)))
        rows = np.nonzero(photo[:, cx])[0]
        if len(rows) and rows[-1] - r["b"][3] > GROUND_FLOOR_M * PX_PER_M:
            r["c"] = "window"
            n += 1
    return n


class Detector:
    """The trained RF-DETR model exported to ONNX, run on CPU tile by tile."""

    def __init__(self, path: str, threshold: float = 0.4):
        import onnxruntime as ort

        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[-1])     # 384 for Nano, 512 for Small, 576 for Medium
        self.threshold = threshold

    def _tile(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.size != TILE:
            t = np.asarray(Image.fromarray(t).resize((self.size, self.size), Image.Resampling.BILINEAR))
        x = ((t.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        dets, logits = self.session.run(None, {self.input_name: x})
        return dets[0], 1 / (1 + np.exp(-logits[0]))

    def detect(self, image: Image.Image, threshold: float | None = None) -> list[dict]:
        th = self.threshold if threshold is None else threshold
        a = np.asarray(image.convert("RGB"))
        h, w = a.shape[:2]
        found = []
        for x0, y0 in tiles(w, h):
            t = np.zeros((TILE, TILE, 3), np.uint8)
            part = a[y0:y0 + TILE, x0:x0 + TILE]
            t[:part.shape[0], :part.shape[1]] = part
            dets, p = self._tile(t)
            for q in range(p.shape[0]):
                k = int(p[q, :len(CLASSES)].argmax())
                if p[q, k] < th:
                    continue
                cx, cy, bw, bh = dets[q] * TILE          # boxes come normalised to the tile
                b = [max(0, x0 + cx - bw / 2), max(0, y0 + cy - bh / 2), min(w, x0 + cx + bw / 2), min(h, y0 + cy + bh / 2)]
                if a[min(h - 1, int((b[1] + b[3]) / 2)), min(w - 1, int((b[0] + b[2]) / 2))].sum() < 20:
                    continue                                  # centre outside the photo
                found.append({"c": CLASSES[k], "b": [round(float(v), 1) for v in b], "p": round(float(p[q, k]), 3)})
        found = nms(found)
        upper_floor_rule(found, a)
        return found


def score(found: list[dict], truth: list[dict], min_iou: float = 0.5) -> dict[str, list[int]]:
    """{class: [right, found, true]}. A found box is right when it overlaps an unused true box of the same class by
    IoU >= min_iou. Boxes whose centre is inside a true «ignore» box (trees, cars, people) are not counted."""
    ign = [t["b"] for t in truth if t["c"] == "ignore"]

    def hidden(r):
        cx, cy = (r["b"][0] + r["b"][2]) / 2, (r["b"][1] + r["b"][3]) / 2
        return any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in ign)

    found = [r for r in found if r["c"] != "ignore" and not hidden(r)]
    truth = [t for t in truth if t["c"] != "ignore" and not hidden(t)]
    res: dict[str, list[int]] = {}
    used: set[int] = set()
    for r in sorted(found, key=lambda r: -r.get("p", 1)):
        best, bj = min_iou, -1
        for j, t in enumerate(truth):
            if j not in used and t["c"] == r["c"]:
                v = iou(r["b"], t["b"])
                if v >= best:
                    best, bj = v, j
        c = res.setdefault(r["c"], [0, 0, 0])
        c[1] += 1
        if bj >= 0:
            used.add(bj)
            c[0] += 1
    for t in truth:
        res.setdefault(t["c"], [0, 0, 0])[2] += 1
    return res


def add_scores(total: dict[str, list[int]], part: dict[str, list[int]]) -> None:
    for c, v in part.items():
        t = total.setdefault(c, [0, 0, 0])
        for k in range(3):
            t[k] += v[k]


def prf(v) -> tuple[float, float, float]:
    """precision, recall, F1 from [right, found, true]"""
    right, found, true = v
    p = right / found if found else 0.0
    r = right / true if true else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ---- facade grammar: boxes -> ground floor, floors, bays --------------------------------------------------------

GROUND = ("door", "shop", "shutter", "awning")
LEVEL_GAP = 1.2   # m between window tops of neighbouring floors is at least ~2.5 m, within a floor less than this
BAY_GAP = 0.8     # m between the centres of boxes of one opening


def _groups(values: list[float], gap: float) -> list[list[float]]:
    """split sorted values where the step between neighbours is more than gap"""
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def grammar(boxes: list[dict], image: Image.Image, px_per_m: float = PX_PER_M) -> dict:
    """Turn boxes into a facade grammar in metres, bottom-up (split along z as in the Lloret 3D grammar):
    a base (ground floor with its doors and shops), then the floors above with their bay rhythm and balcony kind."""
    a = np.asarray(image.convert("RGB"))
    photo = photo_mask(a)
    rows = np.nonzero(photo.any(1))[0]
    cols = np.nonzero(photo.any(0))[0]
    if not len(rows):
        return {"width_m": 0, "height_m": 0, "split": "z", "items": []}
    top, street = rows[0], rows[-1]
    left, right = cols[0], cols[-1]
    m = lambda px: round(float(px) / px_per_m, 2)                     # noqa: E731
    z = lambda y: (street - y) / px_per_m                             # metres above the street

    # the ground floor reaches up to the top of its doors, shop windows and awnings (at least 2.5 m)
    ground = [r for r in boxes if r["c"] in GROUND and z(r["b"][3]) < GROUND_FLOOR_M]
    base_h = max([2.5] + [z(r["b"][1]) + 0.3 for r in ground])
    windows = [r for r in boxes if r["c"] == "window" and z(r["b"][3]) > base_h - 0.3]
    # upper floors: the windows of a floor share their top edge (a balcony door and a window under one lintel);
    # a step of more than LEVEL_GAP starts the next floor
    levels = [float(np.median(g)) for g in _groups([z(r["b"][1]) for r in windows], LEVEL_GAP)]
    floor_h = float(np.median(np.diff(levels))) if len(levels) > 1 else None
    base = {"t": "base", "h": round(base_h, 2),
            "items": [{"t": r["c"], "u": [m(r["b"][0] - left), m(r["b"][2] - left)]} for r in sorted(ground, key=lambda r: r["b"][0])]}

    floors = []
    for k, lv in enumerate(levels):
        on = [r for r in windows if abs(z(r["b"][1]) - lv) <= LEVEL_GAP]
        bal = [r for r in boxes if r["c"] == "balcony" and lv - 2.6 <= z(r["b"][1]) <= lv]
        # a bay is one opening: boxes closer than BAY_GAP (a door and the window next to it) are one bay
        bays = [float(np.mean(g)) for g in _groups([(r["b"][0] + r["b"][2]) / 2 / px_per_m for r in on], BAY_GAP)]
        pitch = float(np.median(np.diff(bays))) if len(bays) > 1 else None
        width = right - left
        cover = sum(r["b"][2] - r["b"][0] for r in bal) / width if width else 0
        kind = "strip" if cover > 0.6 else ("per_bay" if bal else "none")
        floors.append({"t": "floor", "n": k + 1, "lintel_z": round(lv, 2), "bays": len(bays),
                       "bay_m": round(pitch, 2) if pitch else None,
                       "window_m": [round(float(np.median([(r["b"][2] - r["b"][0]) for r in on])) / px_per_m, 2),
                                    round(float(np.median([(r["b"][3] - r["b"][1]) for r in on])) / px_per_m, 2)],
                       "balcony": kind})
    body = {"t": "body", "h": "*", "floor_h": round(floor_h, 2) if floor_h else None, "items": floors}
    items = [base, body]
    if any(r["c"] == "roof" for r in boxes):
        items.append({"t": "roof"})
    return {"width_m": m(right - left), "height_m": m(street - top), "split": "z", "items": items}


def describe(g: dict) -> str:
    """one line a person can read"""
    if not g["items"]:
        return "no facade in the picture"
    base, body = g["items"][0], g["items"][1]
    counts: dict[str, int] = {}
    for it in base["items"]:
        counts[it["t"]] = counts.get(it["t"], 0) + 1
    parts = [f"{g['width_m']:.0f} x {g['height_m']:.0f} m",
             f"ground floor {base['h']:.1f} m" + (": " + ", ".join(f"{n} {c}" for c, n in counts.items()) if counts else "")]
    fl = body["items"]
    if fl:
        bays = [f["bay_m"] for f in fl if f["bay_m"]]
        parts.append(f"{len(fl)} upper floors" + (f" x {body['floor_h']:.1f} m" if body["floor_h"] else ""))
        if bays:
            parts.append(f"bay {float(np.median(bays)):.1f} m")
        kinds = {f["balcony"] for f in fl} - {"none"}
        parts.append("balconies: " + (", ".join(sorted(kinds)) if kinds else "none"))
    return "; ".join(parts)
