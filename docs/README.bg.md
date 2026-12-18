# 🚗 Детекция на обекти с YOLO26: броене на коли, fine-tuning върху KITTI, ONNX export

Видео от улица → **YOLO26** открива превозните средства → **ByteTrack** дава на всяко постоянен ID → броим колко пресичат линия (в двете посоки). После дообучаваме модела върху **KITTI** (8 класа: car, van, truck, pedestrian, ...), оценяваме с **mAP** по класове и го експортваме в **ONNX** (и по избор TensorRT FP16), като мерим скоростта честно.

**Стек:** Python · Ultralytics YOLO26 · PyTorch · OpenCV · ByteTrack · ONNX Runtime · TensorRT · pytest

## Резултати

> Попълва се след пускане в Colab (T4). Числата са празни нарочно.

| Модел | mAP50 | mAP50-95 | AP50-95 car | Latency T4 FP16 | Latency CPU ONNX |
|---|---|---|---|---|---|
| YOLO26n KITTI, imgsz=640, 30 епохи | | | | | |

| Видео | Track-ове | IN | OUT |
|---|---|---|---|
| COCO YOLO26n | | | |
| KITTI fine-tuned | | | |

## Какво показва проектът

- Детекция срещу класификация; формати на кутиите (xyxy, xywh, нормализиран YOLO)
- **IoU и NMS, написани на ръка** и сверени с `torchvision.ops`
- **YOLO26 с и без NMS** (one-to-many срещу one-to-one глава, `nms=False`) и **без DFL**: проверено в теглата и сравнено; NMS-free ONNX export с готов изход `(1, N, 6)`
- **AP/mAP, сметнати на ръка** и сравнени с `model.val()` на същите снимки
- Tracking-by-detection (Kalman + унгарски алгоритъм), ByteTrack
- **Броене при линия** с векторно произведение, веднъж на track (без двойно броене при "трептене")
- Transfer learning върху KITTI; domain shift (камера на кола срещу камера над пътя)
- Export към ONNX/TensorRT, warm-up, pre/inference/post latency, проверка, че изходите съвпадат
- Лиценз: Ultralytics е AGPL-3.0, KITTI е CC BY-NC-SA 3.0 (некомерсиално)

## Структура

```
yolo_detection/
├── yolo_detection.ipynb     # Colab тетрадка с обясненията (генерира се от build_notebook.py)
├── yolo_utils.py            # IoU, NMS, AP, LineCounter, process_video, benchmark
├── build_notebook.py        # .py -> .ipynb (модулът се вгражда с %%writefile)
├── tests/test_yolo_utils.py # 16 теста: 13 бързи (numpy) + 3 с истински YOLO26n на CPU
├── pytest.ini
└── requirements.txt
```

## Пускане

**Colab (препоръчително):** отвори `yolo_detection.ipynb`, *Runtime → Change runtime type → T4 GPU*, *Run all*. За бърза проверка сложи `SMOKE_TEST = True` (1 епоха върху 2% от KITTI, ~5 мин и на CPU).

**Свое видео:** качи го в Colab като `traffic.mp4` и нагласи `LINE` (координати в части от кадъра, напр. `((0, 0.6), (1, 0.6))` = хоризонтална линия на 60% от височината).

**Локално:**
```bash
pip install -r requirements.txt
pytest -q               # 16 теста; трите "slow" свалят yolo26n.pt (~5 MB) от GitHub
python build_notebook.py
```

## Данни и лицензи

- **COCO тегла** (`yolo26n.pt`) и **KITTI** се свалят автоматично от GitHub на Ultralytics.
- **KITTI**: 7 481 снимки, 1242×375, Karlsruhe; лиценз CC BY-NC-SA 3.0.
- **Видео**: `car-detection.mp4` от [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos). Ако свалянето не мине, тетрадката сама прави синтетично видео (автобусът от `bus.jpg`, който минава през кадъра).
- **Ultralytics**: AGPL-3.0. Ок за open source/портфолио; затворен комерсиален продукт иска Enterprise лиценз.

## Какво е проверено и какво не

- ✅ 16 теста минават (Python 3.13, ultralytics 8.4.239, CPU).
- ✅ Цялата тетрадка е изпълнена end-to-end на CPU в `SMOKE_TEST = True` (синтетично видео, 1 епоха върху 2% от KITTI, ONNX export и бенчмарк).
- ❌ Не е пускана на GPU: обучение 30 епохи, TensorRT, истинските числа за mAP и скорост.
- ❌ Intel видеото не можа да се свали в тестовата среда (мрежово ограничение); позицията на линията за него е предположение.
