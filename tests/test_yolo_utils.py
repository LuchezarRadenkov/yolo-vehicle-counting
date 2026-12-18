"""Тестове за yolo_utils. Бързите са само numpy; маркираните slow пускат истински YOLO26n на CPU."""
import numpy as np
import pytest

import yolo_utils as yu


# ---------------- формати и IoU ----------------
def test_box_format_roundtrip():
    box = (100, 50, 300, 250)
    yolo = yu.xyxy_to_yolo(box, 640, 480)
    assert np.allclose(yolo, (200 / 640, 150 / 480, 200 / 640, 200 / 480))
    assert np.allclose(yu.yolo_to_xyxy(yolo, 640, 480), box)


def test_iou_known_values():
    a = [[0, 0, 10, 10]]
    assert yu.box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert yu.box_iou(a, [[20, 20, 30, 30]])[0, 0] == 0.0
    # половин застъпване: сечение 50, обединение 150
    assert yu.box_iou(a, [[5, 0, 15, 10]])[0, 0] == pytest.approx(50 / 150)
    assert yu.box_iou(a, [[[0, 0, 10, 10]], [[5, 0, 15, 10]]][1]).shape == (1, 1)


def test_iou_matches_torchvision():
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (20, 2))
    wh = rng.uniform(5, 50, (20, 2))
    b = np.hstack([xy, xy + wh])
    ours = yu.box_iou(b, b[::-1])
    ref = tv.ops.box_iou(torch.tensor(b), torch.tensor(b[::-1].copy())).numpy()
    assert np.allclose(ours, ref, atol=1e-6)


# ---------------- NMS ----------------
def test_nms_removes_duplicates():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
    scores = [0.9, 0.8, 0.7]
    assert yu.nms(boxes, scores, 0.5) == [0, 2]
    assert yu.nms(boxes, scores, 0.99) == [0, 1, 2]  # висок праг: нищо не се маха


def test_nms_matches_torchvision():
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 200, (200, 2))
    wh = rng.uniform(10, 60, (200, 2))
    b = np.hstack([xy, xy + wh])
    s = rng.uniform(0, 1, 200)
    ref = tv.ops.nms(torch.tensor(b), torch.tensor(s), 0.45).tolist()
    assert yu.nms(b, s, 0.45) == ref


# ---------------- AP ----------------
def test_ap_perfect_and_empty():
    gt = [[[0, 0, 10, 10], [20, 20, 30, 30]]]
    pred = [(np.array(gt[0]), np.array([0.9, 0.8]))]
    assert yu.evaluate_ap(pred, gt)[0.5] == pytest.approx(1.0)
    assert yu.evaluate_ap([(np.zeros((0, 4)), np.zeros(0))], gt)[0.5] == 0.0


def test_ap_ranking_matters():
    gt = [[[0, 0, 10, 10]]]
    good_first = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), np.array([0.9, 0.1]))]
    fp_first = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), np.array([0.1, 0.9]))]
    ap_good = yu.evaluate_ap(good_first, gt)[0.5]
    ap_bad = yu.evaluate_ap(fp_first, gt)[0.5]
    assert ap_good == pytest.approx(1.0)
    assert 0.4 < ap_bad < 0.6  # precision 0.5 при recall 1


def test_duplicate_detection_is_false_positive():
    sc, tp = yu.match_detections([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], [[0, 0, 10, 10]])
    assert tp.tolist() == [1, 0]


def test_stricter_iou_lowers_ap():
    gt = [[[0, 0, 10, 10]]]
    pred = [(np.array([[0, 0, 10, 13]]), np.array([0.9]))]  # IoU = 100/130 ≈ 0.77
    ap = yu.evaluate_ap(pred, gt, iou_thrs=(0.5, 0.75, 0.9))
    assert ap[0.5] == 1.0 and ap[0.75] == 1.0 and ap[0.9] == 0.0


# ---------------- броене при линия ----------------
def test_line_counter_directions():
    c = yu.LineCounter((0, 100), (200, 100))  # хоризонтална линия y=100
    assert c.update(1, (50, 150), "car") is None       # първо виждане
    assert c.update(1, (50, 90), "car") == "in"         # отдолу нагоре
    assert c.update(2, (60, 50), "truck") is None
    assert c.update(2, (60, 120), "truck") == "out"     # отгоре надолу
    assert c.summary() == {"car": {"in": 1, "out": 0}, "truck": {"in": 0, "out": 1}}


def test_line_counter_counts_once_despite_jitter():
    c = yu.LineCounter((0, 100), (200, 100))
    for y in [120, 95, 105, 98, 103, 80]:
        c.update(7, (50, y), "car")
    assert c.totals() == {"in": 1, "out": 0}


def test_line_counter_outside_segment_ignored():
    c = yu.LineCounter((0, 100), (200, 100))
    c.update(1, (300, 150), "car")
    assert c.update(1, (300, 50), "car") is None  # мина правата, но извън отсечката
    assert c.totals() == {"in": 0, "out": 0}


def test_line_counter_point_exactly_on_line():
    c = yu.LineCounter((0, 100), (200, 100))
    c.update(1, (50, 130), "car")
    assert c.update(1, (50, 100), "car") is None  # точно на линията
    assert c.update(1, (50, 70), "car") == "in"   # но пресичането не се губи


# ---------------- истински модел (slow) ----------------
@pytest.fixture(scope="module")
def model():
    yolo = pytest.importorskip("ultralytics")
    try:
        return yolo.YOLO("yolo26n.pt")
    except Exception as e:  # няма интернет
        pytest.skip(f"няма тегла: {e}")


@pytest.fixture(scope="module")
def bus_video(tmp_path_factory, model):
    """Синтетично видео: автобусът от bus.jpg минава отдолу нагоре през кадъра."""
    return yu.make_demo_video(tmp_path_factory.mktemp("vid") / "bus.mp4", model)


@pytest.mark.slow
def test_yolo26_has_nms_free_head(model):
    from ultralytics.utils import ASSETS

    head = model.model.model[-1]
    assert hasattr(head, "one2one_cv2")  # YOLO26: има one-to-one глава (NMS-free)
    assert head.reg_max == 1             # и е без DFL
    img = str(ASSETS / "bus.jpg")
    with_nms = model.predict(img, verbose=False)[0].boxes          # по подразбиране: one-to-many + NMS
    no_nms = model.predict(img, nms=False, verbose=False)[0].boxes  # one-to-one, без NMS
    assert abs(len(with_nms) - len(no_nms)) <= 1
    assert yu.box_iou(with_nms.xyxy.numpy(), no_nms.xyxy.numpy()).max(axis=1).mean() > 0.8


@pytest.mark.slow
def test_process_video_counts_bus(model, bus_video, tmp_path):
    out = tmp_path / "out.mp4"
    stats = yu.process_video(model, bus_video, out, line=((0, 0.5), (1, 0.5)),
                             classes=list(yu.COCO_VEHICLES), imgsz=320, device="cpu")
    assert stats["frames"] == 40
    assert out.exists() and out.stat().st_size > 10_000
    assert stats["totals"] == {"in": 1, "out": 0}, stats
    assert stats["unique_tracks"] >= 1


@pytest.mark.slow
def test_benchmark_and_compare(model, bus_video):
    frames = yu.read_frames(bus_video, n=6)
    b = yu.benchmark(model, frames, imgsz=320, device="cpu", warmup=1)
    assert b["total"] > 0 and {"preprocess", "inference", "postprocess"} <= set(b)
    cmp = yu.compare_outputs(model, model, frames[:3], imgsz=320, device="cpu")
    assert cmp["mean_best_iou"] == pytest.approx(1.0)
    b2 = yu.benchmark(model, frames, imgsz=320, device="cpu", warmup=1, nms=False)
    assert b2["total"] > 0
