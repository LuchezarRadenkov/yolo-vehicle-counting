"""Помощни функции за проекта "Детекция на обекти с YOLO".

Тук са нещата, които искаме да разберем, а не само да извикаме:
IoU, NMS, AP/mAP, броене на пресичания на линия, обработка на видео
с tracking и честно измерване на скоростта. Тестовете (tests/) ползват
същия файл, а тетрадката го записва с %%writefile.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# COCO id-та на превозните средства (моделите на Ultralytics са обучени на COCO, 80 класа)
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


# ---------------------------------------------------------------------------
# 1. Формати на кутиите
# ---------------------------------------------------------------------------
def xyxy_to_yolo(box, img_w, img_h):
    """(x1, y1, x2, y2) в пиксели -> (cx, cy, w, h), нормализирани в [0, 1] (форматът на .txt етикетите)."""
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h)


def yolo_to_xyxy(box, img_w, img_h):
    """Обратното на xyxy_to_yolo."""
    cx, cy, w, h = map(float, box)
    return ((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h)


# ---------------------------------------------------------------------------
# 2. IoU и NMS
# ---------------------------------------------------------------------------
def box_iou(a, b):
    """IoU между всяка кутия от a (N,4) и всяка от b (M,4), формат xyxy. Връща матрица (N, M).

    IoU = площ(сечение) / площ(обединение). 1 = съвпадат, 0 = не се допират.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes, scores, iou_thr=0.5):
    """Класическо greedy Non-Maximum Suppression.

    1) сортираме по увереност; 2) взимаме най-уверената кутия;
    3) махаме всички, които я застъпват с IoU > iou_thr; 4) повтаряме.
    Връща индексите на запазените кутии, подредени по увереност.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return keep


# ---------------------------------------------------------------------------
# 3. AP / mAP (опростена версия на това, което прави model.val())
# ---------------------------------------------------------------------------
def match_detections(det_boxes, det_scores, gt_boxes, iou_thr=0.5):
    """Маркира всяка детекция като TP (1) или FP (0) за ЕДИН клас на ЕДНА снимка.

    Детекциите се обхождат по намаляваща увереност; всяка може да "вземе" най-много
    един ground-truth обект с IoU >= iou_thr, който още не е взет.
    Връща (scores, tp) в реда на обхождане.
    """
    det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-det_scores, kind="stable")
    tp = np.zeros(len(order), dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if len(gt_boxes) == 0 or len(order) == 0:
        return det_scores[order], tp
    ious = box_iou(det_boxes[order], gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for k in range(len(order)):
        cand = np.where(~taken & (ious[k] >= iou_thr))[0]
        if cand.size:
            j = cand[np.argmax(ious[k, cand])]
            taken[j] = True
            tp[k] = 1
    return det_scores[order], tp


def average_precision(scores, tp, n_gt):
    """AP = площта под precision-recall кривата (101-точкова интерполация като в COCO).

    scores, tp: от всички снимки, събрани заедно; n_gt: брой истински обекти от класа.
    """
    if n_gt == 0:
        return float("nan")
    scores = np.asarray(scores, dtype=np.float64)
    tp = np.asarray(tp, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    if tp.sum() == 0:
        return 0.0  # нито една вярна детекция
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # "обвивка": precision на дадено recall = най-добрата precision при това или по-високо recall
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, x, side="left")
    return float(np.mean(mpre[np.clip(idx, 0, len(mpre) - 1)]))


def evaluate_ap(predictions, ground_truths, iou_thrs=(0.5,)):
    """mAP за един клас върху няколко снимки.

    predictions: списък от (boxes, scores) на снимка; ground_truths: списък от boxes на снимка.
    Връща {iou_thr: AP}. Средното по прагове 0.50:0.05:0.95 е "mAP50-95".
    """
    n_gt = sum(len(np.asarray(g).reshape(-1, 4)) for g in ground_truths)
    out = {}
    for thr in iou_thrs:
        all_s, all_tp = [], []
        for (b, s), g in zip(predictions, ground_truths):
            sc, tp = match_detections(b, s, g, thr)
            all_s.append(sc)
            all_tp.append(tp)
        s = np.concatenate(all_s) if all_s else np.zeros(0)
        t = np.concatenate(all_tp) if all_tp else np.zeros(0)
        out[float(thr)] = average_precision(s, t, n_gt)
    return out


# ---------------------------------------------------------------------------
# 4. Броене на пресичания на линия
# ---------------------------------------------------------------------------
def _side(p, a, b):
    """Знак на векторното произведение: от коя страна на правата a->b е точката p (+1, -1 или 0)."""
    v = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return int(np.sign(v))


def _segments_intersect(p1, p2, a, b):
    """Пресича ли отсечката p1->p2 (пътят на обекта за един кадър) отсечката a->b (линията)?"""
    d1, d2 = _side(p1, a, b), _side(p2, a, b)
    d3, d4 = _side(a, p1, p2), _side(b, p1, p2)
    return d1 != d2 and d3 != d4 and d1 != 0 and d2 != 0


@dataclass
class LineCounter:
    """Брои обекти (по track id), които пресичат отсечката a->b.

    "in" = от лявата към дясната страна на a->b (знак +1 -> -1), "out" = обратно.
    Всеки track се брои най-много веднъж (first_cross_only=True), за да не се
    брои два пъти кола, чийто център "трепти" около линията.
    """

    a: tuple
    b: tuple
    first_cross_only: bool = True
    counts: dict = field(default_factory=lambda: {"in": defaultdict(int), "out": defaultdict(int)})
    _last: dict = field(default_factory=dict)
    _counted: set = field(default_factory=set)

    def update(self, track_id, point, label="object"):
        """Подава новата позиция (обикновено центъра на кутията). Връща 'in'/'out' при пресичане, иначе None."""
        if _side(point, self.a, self.b) == 0:
            return None  # точно върху линията: чакаме да мине от другата страна
        prev = self._last.get(track_id)  # последната позиция, която НЕ е върху линията
        self._last[track_id] = point
        if prev is None or (self.first_cross_only and track_id in self._counted):
            return None
        if not _segments_intersect(prev, point, self.a, self.b):
            return None
        direction = "in" if _side(prev, self.a, self.b) > 0 else "out"
        self.counts[direction][label] += 1
        self._counted.add(track_id)
        return direction

    def totals(self):
        return {d: sum(c.values()) for d, c in self.counts.items()}

    def summary(self):
        labels = sorted(set(self.counts["in"]) | set(self.counts["out"]))
        return {lab: {"in": self.counts["in"][lab], "out": self.counts["out"][lab]} for lab in labels}


# ---------------------------------------------------------------------------
# 5. Видео: tracking + броене + анотиран изход
# ---------------------------------------------------------------------------
def _color(i):
    rng = np.random.default_rng(int(i) * 7919 + 17)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def process_video(
    model,
    src,
    dst,
    line=None,
    classes=None,
    conf=0.3,
    imgsz=640,
    tracker="bytetrack.yaml",
    max_frames=None,
    trail=30,
    device=None,
):
    """Детекция + tracking + броене при линия върху видео. Записва анотирано mp4.

    model: ultralytics.YOLO; line: ((x1, y1), (x2, y2)) в пиксели или в части от кадъра (0..1),
    по подразбиране хоризонтална линия през 60% от височината.
    Връща dict със статистика (брой кадри, FPS, уникални track-ове, преброени по клас).
    """
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не мога да отворя видеото: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if line is None:
        line = ((0.0, 0.6), (1.0, 0.6))
    (x1, y1), (x2, y2) = line
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:  # относителни координати
        line = ((x1 * w, y1 * h), (x2 * w, y2 * h))
    a = tuple(map(int, line[0]))
    b = tuple(map(int, line[1]))

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    counter = LineCounter(a, b)
    history = defaultdict(lambda: deque(maxlen=trail))
    names = model.names
    seen_ids = set()
    n = 0
    t_model = 0.0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames is not None and n >= max_frames):
                break
            t1 = time.perf_counter()
            r = model.track(
                frame, persist=True, tracker=tracker, classes=classes, conf=conf,
                imgsz=imgsz, verbose=False, device=device,
            )[0]
            t_model += time.perf_counter() - t1
            boxes = r.boxes
            flash = False
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                cls = boxes.cls.int().cpu().numpy()
                cf = boxes.conf.cpu().numpy()
                for (bx1, by1, bx2, by2), tid, c, s in zip(xyxy, ids, cls, cf):
                    seen_ids.add(int(tid))
                    label = names[int(c)]
                    center = ((bx1 + bx2) / 2, (by1 + by2) / 2)
                    if counter.update(int(tid), center, label):
                        flash = True
                    history[int(tid)].append(tuple(map(int, center)))
                    col = _color(tid)
                    cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), col, 2)
                    cv2.putText(frame, f"#{tid} {label} {s:.2f}", (int(bx1), max(12, int(by1) - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                    pts = np.array(history[int(tid)], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(frame, [pts], False, col, 2)
            cv2.line(frame, a, b, (0, 255, 255) if flash else (0, 0, 255), 3)
            tot = counter.totals()
            cv2.rectangle(frame, (0, 0), (260, 60), (0, 0, 0), -1)
            cv2.putText(frame, f"IN: {tot['in']}  OUT: {tot['out']}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"frame {n}  tracks {len(seen_ids)}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            writer.write(frame)
            n += 1
    finally:
        cap.release()
        writer.release()
    wall = time.perf_counter() - t0
    return {
        "frames": n,
        "video_fps": fps,
        "size": (w, h),
        "line": (a, b),
        "model_fps": n / t_model if t_model else 0.0,
        "pipeline_fps": n / wall if wall else 0.0,
        "unique_tracks": len(seen_ids),
        "counts": counter.summary(),
        "totals": counter.totals(),
        "output": str(dst),
    }


def make_demo_video(dst, model, n_frames=40, size=(640, 480), fps=10):
    """Офлайн резервен вариант: автобусът от bus.jpg (идва с ultralytics) минава отдолу нагоре.

    Ползва се, ако няма интернет за истинското видео. Изрязваме автобуса с самия модел.
    """
    import cv2
    from ultralytics.utils import ASSETS

    img = cv2.imread(str(ASSETS / "bus.jpg"))
    r = model.predict(img, classes=[5], verbose=False)[0]
    x1, y1, x2, y2 = r.boxes.xyxy[0].int().tolist()
    W, H = size
    bus = cv2.resize(img[y1:y2, x1:x2], None, fx=0.35 * W / 640, fy=0.35 * W / 640)
    bh, bw = bus.shape[:2]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(n_frames):
        frame = np.full((H, W, 3), 90, np.uint8)
        y = int(H - bh - i * (H - bh) / (n_frames - 1))
        x = (W - bw) // 3
        frame[y:y + bh, x:x + bw] = bus
        wr.write(frame)
    wr.release()
    return str(dst)


def to_h264(src, dst=None):
    """mp4v (OpenCV) -> H.264, за да се пуска в браузъра/Colab. Нужен е ffmpeg."""
    import subprocess

    dst = dst or str(Path(src).with_name(Path(src).stem + "_h264.mp4"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "26", str(dst)], check=True)
    return dst


# ---------------------------------------------------------------------------
# 6. Скорост
# ---------------------------------------------------------------------------
def read_frames(src, n=50, step=1):
    """Чете до n кадъра от видео (през step) в списък от BGR масиви."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    frames, i = [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    return frames


def benchmark(model, frames, imgsz=640, device=None, warmup=5, **predict_kw):
    """Средно време (ms) на кадър за model.predict, разбито на pre/inference/post.

    Първите warmup кадъра не се броят: първото извикване включва инициализация
    (CUDA контекст, компилиране на графа), което не е честно да мерим.
    predict_kw отиват директно в predict (напр. quantize=16 за FP16, nms=False за NMS-free главата).
    """
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False, **predict_kw)
    acc = defaultdict(float)
    for f in frames:
        r = model.predict(f, imgsz=imgsz, device=device, verbose=False, **predict_kw)[0]
        for k, v in r.speed.items():
            acc[k] += v
    res = {k: v / len(frames) for k, v in acc.items()}
    res["total"] = sum(res.values())
    res["fps"] = 1000.0 / res["total"] if res["total"] else 0.0
    return res


def compare_outputs(model_a, model_b, frames, imgsz=640, conf=0.25, device=None, kw_a=None, kw_b=None):
    """Дават ли два модела (напр. .pt и .onnx) едни и същи детекции?

    kw_a / kw_b: допълнителни аргументи за predict на всеки модел (напр. {"nms": False}).
    Връща средния брой кутии за всеки и средния IoU на най-добре съвпадащите кутии.
    """
    kw_a, kw_b = kw_a or {}, kw_b or {}
    na, nb, ious = [], [], []
    for f in frames:
        ra = model_a.predict(f, imgsz=imgsz, conf=conf, device=device, verbose=False, **kw_a)[0].boxes
        rb = model_b.predict(f, imgsz=imgsz, conf=conf, device=device, verbose=False, **kw_b)[0].boxes
        ba, bb = ra.xyxy.cpu().numpy(), rb.xyxy.cpu().numpy()
        na.append(len(ba))
        nb.append(len(bb))
        if len(ba) and len(bb):
            ious.extend(box_iou(ba, bb).max(axis=1).tolist())
    return {
        "boxes_a": float(np.mean(na)) if na else 0.0,
        "boxes_b": float(np.mean(nb)) if nb else 0.0,
        "mean_best_iou": float(np.mean(ious)) if ious else float("nan"),
    }
