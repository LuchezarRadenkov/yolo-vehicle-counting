"""Генерира yolo_detection.ipynb (един източник на истината за кода: yolo_utils.py).

    python build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


# =============================================================================
md("""
# 🚗 Детекция на обекти с YOLO: броене на коли във видео, fine-tuning и export

**Портфолио проект.** Взимаме най-новия YOLO модел на Ultralytics (**YOLO26**), пускаме го върху видео от улица, **проследяваме** всяка кола с ByteTrack и **броим** колко коли пресичат линия. После го **дообучаваме** върху KITTI (снимки от кола в движение), мерим качеството с **mAP** и го **експортваме в ONNX**, за да сравним скоростта.

**Какво ще научиш (и какво питат на интервю за AI/CV Engineer):**
1. Класификация срещу **детекция** срещу сегментация
2. **Bounding boxes** и форматите им (xyxy, xywh, нормализиран YOLO формат)
3. **IoU**: пишем го на ръка и го сверяваме с torchvision
4. **NMS**: защо е нужен, пишем го на ръка, и как **YOLO26 може без NMS**
5. One-stage срещу two-stage, **anchor-based срещу anchor-free**
6. **Precision, recall, AP, mAP50, mAP50-95**: смятаме AP сами и сверяваме с Ultralytics
7. **Tracking-by-detection**: Kalman филтър, Hungarian matching, ByteTrack
8. **Броене при линия** с векторно произведение (и как да не броиш една кола два пъти)
9. **Fine-tuning** върху нов набор от данни (transfer learning, познато от курса)
10. **Export към ONNX**, FP16, (по избор) TensorRT; честно мерене на latency

**Хардуер:** Colab, *Runtime → Change runtime type → T4 GPU*.
**Време (оценка, непроверена на T4):** инсталация 1 мин, видео 1–2 мин, обучение ~30–45 мин за 30 епохи, export и скорост 3 мин.

> ⚖️ **Лиценз.** Кодът и теглата на Ultralytics са под **AGPL-3.0**. За учебен/портфолио проект в публичен GitHub това е напълно наред. Ако някога сервираш такъв модел в **затворен комерсиален** продукт (дори само като API), AGPL изисква да отвориш кода на цялото приложение, или да купиш Enterprise лиценз от Ultralytics. На интервю е плюс да го знаеш. Алтернативи с по-свободни лицензи (Apache-2.0) са напр. RT-DETR, D-FINE, RF-DETR; провери лиценза им към момента, преди да разчиташ на тях.

> 🧪 Помощните функции (IoU, NMS, AP, броене при линия, обработка на видео) са покрити от `tests/test_yolo_utils.py` (16 теста, вкл. истински YOLO26n на CPU). Цялата тетрадка е пусната end-to-end на CPU в режим `SMOKE_TEST = True`. Истинските числа ще видиш, когато я пуснеш на GPU.
""")

# =============================================================================
md("""
## 1. Теория: какво точно е детекция

| Задача | Вход | Изход | Пример |
|---|---|---|---|
| **Класификация** (курс 2–3) | снимка | един етикет за цялата снимка | "тази снимка е на болен лист" |
| **Локализация** | снимка | етикет + **една** кутия | "котката е тук" |
| **Детекция** | снимка | **произволен брой** (кутия, клас, увереност) | "3 коли, 1 камион, 2 пешеходци, ето къде" |
| **Сегментация** | снимка | маска пиксел по пиксел | "тези пиксели са път, тези са кола" |

Детекцията е по-трудна от класификацията по две причини: **не знаем колко обекта има**, и трябва да предскажем **непрекъснати числа** (координатите на кутията), а не само клас. Затова лосът на детектора има две части: **регресия на кутията** (колко добре кутията пасва, обикновено на база IoU) + **класификация** (кой клас, BCE).

### Bounding box: три формата за едно и също

```
(x1, y1) ┌─────────────┐
         │      ●      │   ● = център (cx, cy)
         │   (cx, cy)  │   w = x2 - x1, h = y2 - y1
         └─────────────┘ (x2, y2)
```
- **xyxy** (пиксели): горен ляв и долен десен ъгъл. Удобно за IoU и рисуване.
- **xywh** (пиксели): център + ширина и височина. Удобно за регресия.
- **YOLO формат** (в `.txt` етикетите): `клас cx cy w h`, всичко **нормализирано** в [0, 1] спрямо размера на снимката. Така етикетът не зависи от резолюцията.

### One-stage срещу two-stage

- **Two-stage** (R-CNN, Fast/Faster R-CNN): 1) предлагаме ~2000 региона, където *може* да има обект; 2) класифицираме всеки. Точни, но бавни.
- **One-stage** (YOLO = *You Only Look Once*, SSD, RetinaNet): една мрежа, **едно минаване**, директно предсказва кутии и класове за всяка позиция от feature map-а. Бързи, затова YOLO е стандартът за видео в реално време.

### Anchor-based срещу anchor-free

- YOLOv2–v7: всяка клетка има няколко **anchor boxes** (предварително избрани форми, напр. "висока и тясна" за хора). Мрежата предсказва *корекции* спрямо тях. Минус: anchor-ите трябва да се настройват за всеки набор от данни.
- **YOLOv8 и след това: anchor-free.** Всяка точка от feature map-а директно предсказва разстоянието до четирите страни на кутията. По-просто и обобщава по-добре.

### YOLO26 (текущата версия, януари 2026): какво е новото

- **Може без NMS (end-to-end).** По-старите YOLO-та предсказват много припокриващи се кутии за един обект и после **NMS** (секция 3) ги чисти. YOLO26 има **две глави**: *one-to-many* (класическа, иска NMS) и *one-to-one*: при обучение всеки истински обект се присвоява на **точно една** предикция (идеята идва от DETR и YOLOv10), така тази глава сама се научава да не дублира. Двете се обучават заедно. NMS-free режимът дава по-прост export и по-предвидима латентност.
  - ⚠️ **Подробност, която е лесно да пропуснеш:** в текущата версия на библиотеката (ultralytics 8.4.x) **по подразбиране** `predict`/`val`/`export` ползват *one-to-many* главата + NMS (`nms=None`). NMS-free главата се включва с **`nms=False`**. Ще сравним двата режима в секция 3 и ще експортнем NMS-free модел в секция 7.
- **Без DFL** (Distribution Focal Loss): YOLOv8–11 предсказват разпределение за всяка страна на кутията; YOLO26 се връща към директна регресия, което олекотява export-а за телефони и edge устройства.
- **ProgLoss + STAL**: по-добро балансиране на лоса и присвояване на етикети за **малки обекти** (точно като далечните коли в KITTI).
- **MuSGD**: оптимизатор, смес от SGD и Muon (идва от обучението на LLM-и).

> Ще проверим "без NMS" и "без DFL" директно в теглата на модела в секция 3.
""")

# =============================================================================
md("""
## 2. Инсталация и настройки
""")

code("""
!pip -q install "ultralytics>=8.4" onnx onnxslim
import ultralytics, torch
ultralytics.checks()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "няма (ще е бавно)")
""")

md("""
Всички "копчета" са на едно място. `SMOKE_TEST = True` пуска всичко в миниатюра (1 епоха върху 2% от данните, малки снимки, кратко видео), за да провериш, че кодът върви, без да чакаш. За истинския резултат го остави `False`.
""")

code("""
from pathlib import Path

SMOKE_TEST = False          # True = бърза проверка на кода (работи и на CPU)

MODEL_NAME = "yolo26n.pt"   # n < s < m < l < x: по-голям = по-точен и по-бавен
# Публично тестово видео с коли от Intel (по README на репото: CC BY 4.0). Може да качиш свое като traffic.mp4.
VIDEO_URL = "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4"
VIDEO_PATH = Path("traffic.mp4")
LINE = ((0.0, 0.6), (1.0, 0.6))  # линия за броене, в части от кадъра: ((x1, y1), (x2, y2))

EPOCHS, FRACTION, IMGSZ, BATCH, MAX_FRAMES = 30, 1.0, 640, 16, None
if SMOKE_TEST:
    EPOCHS, FRACTION, IMGSZ, BATCH, MAX_FRAMES = 1, 0.02, 320, 8, 60

DEVICE = 0 if torch.cuda.is_available() else "cpu"
WORK = Path("yolo_work"); WORK.mkdir(exist_ok=True)
print(f"{SMOKE_TEST=} {EPOCHS=} {FRACTION=} {IMGSZ=} {DEVICE=}")
""")

md("""
Помощните функции са в отделен модул (същият, който тестовете проверяват). `%%writefile` го записва до тетрадката. Прочети го: всичко в него е обяснено по-долу.
""")

code("%%writefile yolo_utils.py\n" + (ROOT / "yolo_utils.py").read_text(encoding="utf-8").rstrip("\n"))

code("""
import importlib, yolo_utils as yu
importlib.reload(yu)
import numpy as np, cv2, pandas as pd, matplotlib.pyplot as plt
from ultralytics import YOLO

def show(img_bgr, title=None, size=(10, 6)):
    plt.figure(figsize=size); plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); plt.axis("off")
    if title: plt.title(title)
    plt.show()
""")

# =============================================================================
md("""
## 3. Първа детекция и какво има вътре в резултата

Моделът е обучен на **COCO** (80 класа: хора, коли, кучета, чаши...). Пускаме го върху снимка, която идва с библиотеката.
""")

code("""
from ultralytics.utils import ASSETS

model = YOLO(MODEL_NAME)   # тегла ~5 MB, свалят се от GitHub
img = cv2.imread(str(ASSETS / "bus.jpg"))
r = model.predict(img, conf=0.25, verbose=False)[0]
show(r.plot(), "YOLO26n върху bus.jpg")

df = pd.DataFrame({
    "клас": [model.names[int(c)] for c in r.boxes.cls],
    "увереност": r.boxes.conf.cpu().numpy().round(3),
    **dict(zip(["x1", "y1", "x2", "y2"], r.boxes.xyxy.cpu().numpy().round(1).T)),
})
print("Размер на снимката:", r.orig_shape, "| време (ms):", {k: round(v, 1) for k, v in r.speed.items()})
df
""")

md("""
`r.boxes` съдържа всичко: `xyxy`, `xywh`, `xywhn` (нормализиран YOLO формат), `conf`, `cls`. Проверка на формата с нашата функция:
""")

code("""
h, w = r.orig_shape
ours = yu.xyxy_to_yolo(r.boxes.xyxy[0].tolist(), w, h)
print("наша функция :", np.round(ours, 4))
print("ultralytics  :", r.boxes.xywhn[0].cpu().numpy().round(4))
""")

md("""
### IoU (Intersection over Union)

$$\\text{IoU}(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$$

IoU е "линийката" на детекцията: с нея решаваме дали предикцията е уцелила обекта (обикновено IoU ≥ 0.5), с нея NMS маха дублираните кутии, с нея tracker-ът свързва кутиите между кадрите. Нашата версия е векторизирана: сравнява N кутии с M кутии наведнъж.
""")

code("""
import torch, torchvision
A = np.array([[100, 100, 300, 300]])
B = np.array([[200, 150, 400, 350], [100, 100, 300, 300], [500, 500, 600, 600]])
print("наш IoU      :", yu.box_iou(A, B).round(3))
print("torchvision  :", torchvision.ops.box_iou(torch.tensor(A), torch.tensor(B)).numpy().round(3))

canvas = np.full((420, 650, 3), 255, np.uint8)
cv2.rectangle(canvas, (100, 100), (300, 300), (255, 0, 0), 3)
cv2.rectangle(canvas, (200, 150), (400, 350), (0, 0, 255), 3)
cv2.rectangle(canvas, (200, 150), (300, 300), (0, 200, 0), -1)
cv2.putText(canvas, f"IoU = {yu.box_iou(A, B[:1])[0,0]:.3f}", (420, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
show(canvas, "зелено = сечение; сечение / обединение = IoU", (7, 4.5))
""")

md("""
### NMS (Non-Maximum Suppression)

Класическите детектори дават **десетки кутии за един обект** (всяка съседна позиция на feature map-а "вижда" колата). NMS ги чисти:
1. сортирай по увереност; 2) вземи най-уверената; 3) махни всички, които я застъпват с IoU > праг (напр. 0.5); 4) повтаряй.

Минуси: прагът е хиперпараметър (две коли една до друга в задръстване може да се "слеят"), и NMS е последователен алгоритъм извън мрежата, което усложнява export-а. Затова YOLO26 го премахва. Ето нашата версия срещу torchvision върху шумни кутии около три "истински" обекта:
""")

code("""
rng = np.random.default_rng(0)
true = np.array([[50, 60, 180, 160], [150, 80, 260, 200], [320, 50, 450, 190]], float)
noisy = np.concatenate([t + rng.normal(0, 8, (15, 4)) for t in true])
scores = rng.uniform(0.3, 1.0, len(noisy))

keep = yu.nms(noisy, scores, iou_thr=0.5)
ref = torchvision.ops.nms(torch.tensor(noisy), torch.tensor(scores), 0.5).tolist()
print(f"{len(noisy)} кутии -> {len(keep)} след NMS | съвпада с torchvision: {keep == ref}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, idx, title in [(ax[0], range(len(noisy)), "преди NMS"), (ax[1], keep, "след NMS")]:
    c = np.full((260, 500, 3), 255, np.uint8)
    for i in idx:
        x1, y1, x2, y2 = noisy[i].astype(int)
        cv2.rectangle(c, (x1, y1), (x2, y2), (0, 0, 255), 1 if title == "преди NMS" else 2)
    a.imshow(c[..., ::-1]); a.set_title(title); a.axis("off")
plt.show()
""")

md("""
**Проверка в самите тегла:** главата на YOLO26 има и обикновените `cv2/cv3` (one-to-many), и `one2one_cv2/cv3` (one-to-one), и `reg_max = 1`, т.е. без DFL (при YOLOv8/11 е 16). После пускаме същата снимка в двата режима.
""")

code("""
head = model.model.model[-1]
print("модули на главата:", [n for n, _ in head.named_children()])
print("reg_max:", head.reg_max, "-> без DFL" if head.reg_max == 1 else "-> с DFL")
model.info()

rows = {}
for mode, kw in [("one-to-many + NMS (по подразбиране)", {}), ("one-to-one, без NMS (nms=False)", {"nms": False})]:
    b = yu.benchmark(model, [img] * 20, imgsz=IMGSZ, device=DEVICE, warmup=3, **kw)
    r_ = model.predict(img, imgsz=IMGSZ, verbose=False, **kw)[0]
    rows[mode] = {"кутии": len(r_.boxes), "увер. (мин-макс)": f"{r_.boxes.conf.min():.2f}-{r_.boxes.conf.max():.2f}",
                  "postprocess ms": round(b["postprocess"], 2), "общо ms": round(b["total"], 2)}
pd.DataFrame(rows).T
""")

md("""
Двата режима намират едни и същи обекти; увереностите се различават, защото са различни глави. Ultralytics държи NMS режима по подразбиране, защото на COCO дава малко по-високо mAP; NMS-free режимът печели при export и на устройства, където NMS е бавен или не се поддържа. На CPU с малко обекти разликата в `postprocess` е малка; при стотици кутии (тълпа, паркинг) NMS тежи повече.
""")

# =============================================================================
md("""
## 4. Видео: детекция + tracking + броене на коли

### Tracking-by-detection

Детекторът гледа всеки кадър **поотделно** и не знае, че колата в кадър 10 е същата като в кадър 11. За броене ни трябва **идентичност** (track ID). Tracker-ът добавя това:

1. **Предсказване** (Kalman филтър): от предишните позиции и скоростта пресмята къде *би трябвало* да е всяка известна кола сега.
2. **Свързване** (data association): сравнява предсказаните кутии с новите детекции по **IoU** и решава кое на кое отговаря с **унгарския алгоритъм** (оптимално 1:1 съпоставяне).
3. **Управление**: несвързана детекция → нов track; track без детекция → пазим го `track_buffer` кадъра (колата може да е зад камион), после го трием.

**ByteTrack** добавя един трик: детекциите с **ниска увереност** (0.1–0.25) не се изхвърлят, а се ползват във **втори кръг** само за вече съществуващи track-ове. Частично закрита кола често има ниска увереност, а без този кръг track-ът ѝ се губи и после колата получава **ново ID** (ID switch → двойно броене). **BoT-SORT** (другата опция в Ultralytics) добавя компенсация на движението на камерата и ReID (визуален отпечатък).

### Броене при линия

За всеки track пазим предишния център. Дали точка `p` е отляво или отдясно на линията `a → b` казва знакът на **векторното произведение**:

$$s(p) = (b_x - a_x)(p_y - a_y) - (b_y - a_y)(p_x - a_x)$$

Когато знакът се смени между два кадъра **и** пътят на центъра пресича самата отсечка (не само безкрайната права), броим едно пресичане. Посоката идва от това от кой знак към кой минаваме. Всеки track се брои най-много веднъж, иначе кола, която "трепти" около линията, ще се брои многократно (тестовете проверяват точно това).

> За хоризонтална линия, начертана отляво надясно (в координатите на снимката `y` расте надолу): **IN** = отдолу нагоре, **OUT** = отгоре надолу.
""")

code("""
import urllib.request

if not VIDEO_PATH.exists():
    try:
        urllib.request.urlretrieve(VIDEO_URL, VIDEO_PATH)
        cap = cv2.VideoCapture(str(VIDEO_PATH)); ok = cap.read()[0]; cap.release()
        if not ok:
            raise ValueError("файлът не е видео")
        print("Свалено:", VIDEO_URL)
    except Exception as e:
        print(f"⚠️ Не успях да сваля видеото ({e}). Ползвам синтетично (автобус, който минава през кадъра).")
        VIDEO_PATH.unlink(missing_ok=True)
        VIDEO_PATH = Path(yu.make_demo_video(WORK / "demo.mp4", model, n_frames=60))

cap = cv2.VideoCapture(str(VIDEO_PATH))
n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2); _, mid = cap.read(); cap.release()
print(f"{VIDEO_PATH}: {n_frames} кадъра, {fps:.0f} FPS, {W}x{H}, {n_frames / fps:.1f} s")

(a, b) = [(int(x * W), int(y * H)) for x, y in LINE]
preview = mid.copy(); cv2.line(preview, a, b, (0, 0, 255), 3)
show(preview, "Средният кадър с линията. Ако не пресича пътя, промени LINE в настройките.")
""")

md("""
Пускаме детекция + ByteTrack само за превозните средства от COCO (`car`, `motorcycle`, `bus`, `truck`). `conf=0.3` е компромис: по-нисък праг дава повече фалшиви кутии, по-висок изпуска далечни коли.
""")

code("""
model = YOLO(MODEL_NAME)  # нов обект = чист tracker (persist=True пази състояние между кадрите)
stats = yu.process_video(
    model, VIDEO_PATH, WORK / "counted_coco.mp4", line=LINE,
    classes=list(yu.COCO_VEHICLES), conf=0.3, imgsz=IMGSZ, tracker="bytetrack.yaml",
    max_frames=MAX_FRAMES, device=DEVICE,
)
print(f"Кадри: {stats['frames']} | модел: {stats['model_fps']:.1f} FPS | целият pipeline: {stats['pipeline_fps']:.1f} FPS")
print(f"Уникални track-ове: {stats['unique_tracks']} | пресичания: {stats['totals']}")
pd.DataFrame(stats["counts"]).T
""")

code("""
from IPython.display import Video, display

web = yu.to_h264(WORK / "counted_coco.mp4")
display(Video(web, embed=True, width=720))
""")

md("""
**Какво да гледаш във видеото:**
- Сменя ли някоя кола номера си (ID switch)? Обикновено при закриване или когато колата е далеч и малка.
- `unique_tracks` е горна граница на броя коли: ID switch-ът създава "нови" коли. Затова броим **пресичания на линия**, а не уникални ID-та: по-устойчиво е.
- Пробвай `tracker="botsort.yaml"`, друг `conf`, или по-голям модел (`yolo26s.pt`) и сравни.

> ⚠️ Броят е проверен само на око. За истинска оценка на tracking се ползват метрики като **MOTA/IDF1/HOTA** върху видео с ръчно маркирани ID-та (напр. MOT17). Добра следваща стъпка.
""")

# =============================================================================
md("""
## 5. Fine-tuning върху KITTI

COCO моделът вижда коли, но е обучен на снимки "отвсякъде". **KITTI** е набор от снимки от камера на кола в Карлсруе (7 481 снимки, 1242×375, 8 класа: `car, van, truck, pedestrian, person_sitting, cyclist, tram, misc`). Дообучаването е **transfer learning**, точно като в курса: тръгваме от COCO теглата (backbone-ът вече разпознава ръбове, колела, прозорци) и учим новите класове и новия "стил" снимки.

- Ultralytics сваля KITTI автоматично от своя GitHub (~390 MB), вече в YOLO формат, с разделяне train/val 80/20.
- **Лиценз на KITTI: CC BY-NC-SA 3.0** (само некомерсиално). За портфолио е ок.
- Разлика с COCO: тук `van` и `truck` са отделни от `car`, а `misc` и `person_sitting` са редки → очаквай ниско AP за тях.

### Как изглеждат етикетите
""")

code("""
from ultralytics.data.utils import check_det_dataset

data = check_det_dataset("kitti.yaml")  # сваля, ако го няма
names = data["names"]
train_imgs = sorted(Path(data["train"]).glob("*.png")) + sorted(Path(data["train"]).glob("*.jpg"))
val_imgs = sorted(Path(data["val"]).glob("*.png")) + sorted(Path(data["val"]).glob("*.jpg"))
print(f"train: {len(train_imgs)} | val: {len(val_imgs)} | класове: {names}")

def label_path(img_path):
    p = Path(img_path); return p.parents[2] / "labels" / p.parent.name / (p.stem + ".txt")

sample = train_imgs[3]
txt = label_path(sample).read_text().strip().splitlines()
print(f"\\n{label_path(sample).name} (клас cx cy w h, нормализирани):"); print("\\n".join(txt[:5]))

img = cv2.imread(str(sample)); h, w = img.shape[:2]
for line in txt:
    c, *box = line.split()
    x1, y1, x2, y2 = map(int, yu.yolo_to_xyxy(list(map(float, box)), w, h))
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, names[int(c)], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
show(img, "Етикетите, нарисувани с нашата yolo_to_xyxy", (14, 4.5))
""")

code("""
# Колко обекта от всеки клас има в train? (небалансираност)
from collections import Counter
cnt = Counter()
for p in train_imgs:
    lp = label_path(p)
    if lp.exists():
        cnt.update(int(l.split()[0]) for l in lp.read_text().splitlines() if l.strip())
pd.Series({names[k]: v for k, v in sorted(cnt.items())}, name="обекти").to_frame().T
""")

md("""
### Обучение

Важните параметри:
- `epochs`: колко пъти минаваме през данните; `patience`: спира рано, ако validation mAP не се подобрява.
- `imgsz=640`: снимките се смаляват до 640 по дългата страна (KITTI е 1242 широко → далечните коли стават мъничко; `imgsz=1280` помага за малки обекти, но е ~4× по-бавно).
- `fraction`: каква част от train да ползваме (за бързи експерименти).
- Аугментации по подразбиране: **mosaic** (4 снимки в една), промяна на цвят/яркост, мащаб, хоризонтален flip. Mosaic се изключва в последните 10 епохи (`close_mosaic`), за да се "успокои" моделът на реални снимки.
- `optimizer="auto"` при YOLO26 избира MuSGD/AdamW според дължината на обучението.
""")

code("""
ft = YOLO(MODEL_NAME)
ft.train(
    data="kitti.yaml", epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, fraction=FRACTION,
    device=DEVICE, patience=10, seed=0, workers=2,
    project=str(WORK.resolve() / "runs"), name="kitti", exist_ok=True, plots=True,
)
BEST = Path(ft.trainer.best)
print("Най-добрите тегла:", BEST)
""")

code("""
run_dir = BEST.parents[1]
for f in ["results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"]:
    p = run_dir / f
    if p.exists():
        show(cv2.imread(str(p)), f, (14, 7))
""")

md("""
**Как да четеш `results.png`:** `box_loss` (колко добре пасват кутиите) и `cls_loss` (класовете) трябва да падат и в train, и във val. Ако train пада, а val се качва: overfitting. `metrics/mAP50-95(B)` е числото, което реално гледаме.

## 6. Метрики: precision, recall, AP, mAP

За **един клас** (напр. `car`):
- Всяка детекция е **TP** (уцелила е незает истински обект с IoU ≥ праг) или **FP** (празно място, дубликат, или лошо позиционирана). Неоткритите истински обекти са **FN**.
- **Precision** = TP / (TP + FP): от това, което моделът каза, колко е вярно. **Recall** = TP / (TP + FN): от истинските коли, колко намери.
- Подреждаме детекциите по увереност и минаваме прага от високо към ниско: recall расте, precision обикновено пада. Това е **PR кривата**.
- **AP** = площта под PR кривата (COCO я смята в 101 точки). AP не зависи от един конкретен `conf` праг: оценява цялото подреждане.
- **mAP50** = средно AP по класовете при IoU ≥ 0.5. **mAP50-95** = средно и по 10 прага IoU (0.50, 0.55, …, 0.95): наказва неточните кутии. Това е основната COCO метрика.

> Защо при валидация `conf=0.001`? За да получим цялата PR крива. В production избираш праг (напр. 0.3) според това дали ти е по-скъп FP или FN.
""")

code("""
best = YOLO(BEST)
metrics = best.val(data="kitti.yaml", imgsz=IMGSZ, batch=BATCH, device=DEVICE, plots=False, verbose=False)
rows = []
for i, c in enumerate(metrics.box.ap_class_index):
    p, r_, ap50, ap = metrics.box.class_result(i)
    rows.append({"клас": names[int(c)], "precision": p, "recall": r_, "AP50": ap50, "AP50-95": ap})
per_class = pd.DataFrame(rows).set_index("клас").round(3)
print(f"mAP50 = {metrics.box.map50:.3f} | mAP50-95 = {metrics.box.map:.3f}")
per_class.to_csv(WORK / "kitti_per_class.csv")
per_class
""")

md("""
### Провери си разбирането: смятаме AP за `car` сами

Пускаме модела върху част от val снимките с `conf=0.001` и подаваме кутиите на нашата `evaluate_ap`. Числото трябва да е **близо** до това на Ultralytics за същите снимки (не идентично: Ultralytics интерполира PR кривата малко по-различно).
""")

code("""
subset = val_imgs[: (40 if SMOKE_TEST else 300)]
CAR = [k for k, v in names.items() if v == "car"][0]
preds, gts = [], []
for p in subset:
    r = best.predict(str(p), conf=0.001, imgsz=IMGSZ, device=DEVICE, verbose=False, classes=[CAR], max_det=300)[0]
    preds.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
    h, w = r.orig_shape
    lines = [l.split() for l in label_path(p).read_text().splitlines() if l.strip()] if label_path(p).exists() else []
    gts.append(np.array([yu.yolo_to_xyxy(list(map(float, l[1:])), w, h) for l in lines if int(l[0]) == CAR]).reshape(-1, 4))

ours = yu.evaluate_ap(preds, gts, iou_thrs=np.arange(0.5, 0.96, 0.05).round(2))

sub_txt = WORK / "val_subset.txt"; sub_txt.write_text("\\n".join(str(p.resolve()) for p in subset))
sub_yaml = WORK / "kitti_subset.yaml"
sub_yaml.write_text(f"path: {Path(data['path']).resolve()}\\ntrain: {sub_txt.resolve()}\\nval: {sub_txt.resolve()}\\nnames: {dict(names)}\\n")
m_sub = best.val(data=str(sub_yaml), imgsz=IMGSZ, batch=BATCH, device=DEVICE, plots=False, verbose=False)
i_car = list(m_sub.box.ap_class_index).index(CAR)
_, _, ul_ap50, ul_ap = m_sub.box.class_result(i_car)
print(f"car, {len(subset)} снимки | наш AP50 = {ours[0.5]:.3f}  vs Ultralytics {ul_ap50:.3f}")
print(f"                  | наш AP50-95 = {np.mean(list(ours.values())):.3f}  vs Ultralytics {ul_ap:.3f}")
""")

md("""
### Преди и след: COCO модел срещу дообучения

Същите val снимки. Гледай малките далечни коли и камионите/бусовете (COCO няма клас `van`).
""")

code("""
coco = YOLO(MODEL_NAME)
for p in val_imgs[:3]:
    a = coco.predict(str(p), conf=0.3, imgsz=IMGSZ, device=DEVICE, verbose=False)[0].plot()
    b = best.predict(str(p), conf=0.3, imgsz=IMGSZ, device=DEVICE, verbose=False)[0].plot()
    show(np.vstack([a, b]), "горе: COCO (преди) | долу: KITTI fine-tuned (след)", (14, 8))
""")

md("""
Дообученият модел върху видеото. Броим само `car`, `van`, `truck`. Внимание: KITTI е заснет от **кола на нивото на пътя**; ако видеото е от висока камера (като Intel видеото), дообученият модел може да е **по-слаб** от COCO модела. Това е **domain shift** и е важен урок: моделът е толкова добър, колкото данните приличат на реалността, в която ще работи.
""")

code("""
veh = [k for k, v in names.items() if v in ("car", "van", "truck")]
best_track = YOLO(BEST)
stats_ft = yu.process_video(
    best_track, VIDEO_PATH, WORK / "counted_kitti.mp4", line=LINE, classes=veh, conf=0.3,
    imgsz=IMGSZ, max_frames=MAX_FRAMES, device=DEVICE,
)
print("COCO  :", stats["totals"], "| track-ове:", stats["unique_tracks"])
print("KITTI :", stats_ft["totals"], "| track-ове:", stats_ft["unique_tracks"])
display(Video(yu.to_h264(WORK / "counted_kitti.mp4"), embed=True, width=720))
""")

# =============================================================================
md("""
## 7. Export към ONNX и сравнение на скоростта

**Защо export?** `.pt` файлът изисква PyTorch (~2 GB) и Python. **ONNX** е отворен формат за графа на мрежата; пуска се с **ONNX Runtime** (малък, бърз, има го за C++, C#, Java, JavaScript, мобилни). От ONNX се стига и до **TensorRT** (NVIDIA GPU), OpenVINO (Intel CPU), CoreML (Apple).

**Как мерим честно:**
- **Warm-up**: първите извиквания включват инициализация (CUDA контекст, оптимизиране на графа); не ги броим.
- Мерим **pre-process / inference / post-process** поотделно (Ultralytics ги дава в `r.speed`).
- **Latency** (ms за 1 кадър, batch=1) е важна за видео в реално време; **throughput** (кадри/сек при голям batch) е важна за офлайн обработка. Тук мерим latency.
- Проверяваме, че ONNX дава **същите** кутии (среден IoU близо до 1). Малки разлики са нормални: `.pt` моделът в Python подава правоъгълна снимка с минимален padding, а статичният ONNX иска точно квадрат `IMGSZ×IMGSZ`, така че входовете не са бит по бит еднакви.
""")

md("""
Експортваме с **`nms=False`**: в ONNX графа влиза one-to-one главата и изходът е директно готов списък `(1, N, 6)` = `x1, y1, x2, y2, увереност, клас`. Без NMS код в C++/JS/мобилното приложение: огромно улеснение при deploy. (С `nms=None` изходът е суров тензор `(1, 4 + брой класове, брой позиции)` и NMS трябва да се пише отделно.)
""")

code("""
import onnx
onnx_path = best.export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False, nms=False)
g = onnx.load(onnx_path).graph
print("ONNX вход :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])
print("ONNX изход:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.output])
print(f"Размер: ONNX {Path(onnx_path).stat().st_size / 1e6:.1f} MB | .pt {BEST.stat().st_size / 1e6:.1f} MB")
onnx_model = YOLO(onnx_path, task="detect")
""")

code("""
frames = yu.read_frames(VIDEO_PATH, n=20 if SMOKE_TEST else 100, step=2)
bench = {}
gpu = torch.cuda.is_available()
E2E = {"nms": False}  # всички редове в един и същ режим (one-to-one), за да е честно
if gpu:
    bench["PyTorch GPU FP32"] = yu.benchmark(best, frames, IMGSZ, device=0, **E2E)
    bench["PyTorch GPU FP16"] = yu.benchmark(best, frames, IMGSZ, device=0, quantize=16, **E2E)
bench["ONNX Runtime CPU"] = yu.benchmark(onnx_model, frames, IMGSZ, device="cpu")
cpu_frames = frames[: max(10, len(frames) // 4)]
bench["PyTorch CPU"] = yu.benchmark(best, cpu_frames, IMGSZ, device="cpu", **E2E)
bench["PyTorch CPU + NMS"] = yu.benchmark(best, cpu_frames, IMGSZ, device="cpu")

speed = pd.DataFrame(bench).T[["preprocess", "inference", "postprocess", "total", "fps"]].round(2)
speed.to_csv(WORK / "speed.csv")
print("ONNX срещу .pt (CPU):", yu.compare_outputs(best, onnx_model, frames[:10], IMGSZ, device="cpu", kw_a=E2E))
speed
""")

code("""
ax = speed["total"].sort_values().plot.barh(figsize=(8, 0.6 * len(speed) + 1), color="#4C78A8")
ax.bar_label(ax.containers[0], fmt="%.1f ms", padding=3)
ax.set_xlabel("ms на кадър (по-малко е по-добре)"); ax.set_title(f"YOLO26n KITTI, imgsz={IMGSZ}, batch=1")
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.show()
""")

md("""
**По избор: TensorRT FP16** (само на NVIDIA GPU, export-ът отнема няколко минути). На T4 обикновено е най-бързият вариант. Ако нещо не се инсталира, клетката просто пише грешката.
""")

code("""
DO_TENSORRT = torch.cuda.is_available() and not SMOKE_TEST
if DO_TENSORRT:
    try:
        engine = best.export(format="engine", imgsz=IMGSZ, quantize=16, nms=False, device=0)
        trt = YOLO(engine, task="detect")
        bench["TensorRT FP16"] = yu.benchmark(trt, frames, IMGSZ, device=0)
        speed = pd.DataFrame(bench).T[["preprocess", "inference", "postprocess", "total", "fps"]].round(2)
        speed.to_csv(WORK / "speed.csv")
        print("TensorRT срещу .pt:", yu.compare_outputs(best, trt, frames[:10], IMGSZ, device=0, kw_a=E2E))
        display(speed)
    except Exception as e:
        print("TensorRT не мина:", e)
else:
    print("Пропускам TensorRT (няма GPU или SMOKE_TEST).")
""")

md("""
**Какво да забележиш:**
- На GPU **inference** често е по-малко от **pre/post-process**: при малък модел тясното място вече не е мрежата, а преоразмеряването на кадъра и копирането между CPU и GPU.
- FP16 на T4 (Tensor Cores) дава ускорение почти без загуба на точност. INT8 квантуване дава още, но иска калибрационни данни (`int8=True, data=...`).
- ONNX на CPU обикновено е по-бърз от PyTorch на CPU, защото ONNX Runtime слива операции и няма overhead на Python.

## 8. Запази резултатите
""")

code("""
import shutil
out = WORK / "deliverables"; out.mkdir(exist_ok=True)
for p in [BEST, Path(onnx_path), WORK / "kitti_per_class.csv", WORK / "speed.csv",
          WORK / "counted_coco_h264.mp4", WORK / "counted_kitti_h264.mp4", run_dir / "results.png"]:
    if Path(p).exists():
        shutil.copy(p, out / Path(p).name)
zip_path = shutil.make_archive("yolo_results", "zip", out)
print("Готово:", zip_path, sorted(x.name for x in out.iterdir()))
try:
    from google.colab import files; files.download(zip_path)
except ImportError:
    pass
""")

# =============================================================================
md("""
## 9. Обобщение и въпроси за интервю

**Какво направихме:** COCO YOLO26n → видео с tracking и броене на коли → fine-tuning върху KITTI с mAP по класове (и собствена проверка на AP) → ONNX/TensorRT export с честно мерене на скоростта.

**Въпроси, които е добре да можеш да отговориш:**
1. *Детекция срещу класификация?* Неизвестен брой обекти + регресия на координати, не само етикет.
2. *Какво е IoU и къде се ползва?* Сечение/обединение; при оценка (TP или FP), в NMS, в tracking, в лоса за кутиите.
3. *Какво прави NMS и как YOLO26 минава без него?* Маха дублирани кутии; YOLO26 има и one-to-one глава, обучена да дава по една кутия на обект (`nms=False`) → по-прост export и стабилна латентност. В библиотеката по подразбиране още се ползва one-to-many + NMS.
4. *mAP50 срещу mAP50-95?* Второто осреднява по строги IoU прагове → наказва неточни кутии.
5. *Защо при валидация `conf=0.001`?* За да се построи цялата PR крива; AP не зависи от един праг.
6. *Как работи ByteTrack?* Kalman предсказване + IoU + унгарски алгоритъм; втори кръг с детекции с ниска увереност → по-малко изгубени track-ове при закриване.
7. *Как избягваш двойно броене?* Броим пресичане на линия по track ID, веднъж на track; знак на векторното произведение + проверка, че отсечките се пресичат.
8. *Моделът е добър на KITTI, но слаб на твоята камера. Защо?* Domain shift (ъгъл, резолюция, осветление). Решение: събери и маркирай малко данни от твоята камера, fine-tune.
9. *Как ускоряваш inference?* По-малък модел, по-малък `imgsz`, FP16/INT8, ONNX Runtime/TensorRT, batching, по-рядко детектиране + tracking между кадрите.
10. *Лицензът на Ultralytics?* AGPL-3.0: ок за open source; за затворен продукт иска Enterprise лиценз.

**Следващи стъпки:**
- Сервиране на ONNX модела през FastAPI-то от проекта `model_api` (endpoint, който приема снимка и връща кутии).
- Gradio демо за качване на видео; публикуване в Hugging Face Spaces.
- Оценка на tracking с MOTA/IDF1 върху MOT17; сравнение ByteTrack срещу BoT-SORT.
- `imgsz=1280` или SAHI (нарязване на снимката на парчета) за малките далечни коли.
- INT8 квантуване и мерене на загубата в mAP.
- Собствен мини-набор: 100–200 кадъра от българска улица, маркирани с CVAT или Label Studio.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = ROOT / "yolo_detection.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{out.name}: {len(cells)} клетки")
