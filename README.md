# yolo-vehicle-counting

Counting cars crossing a line in a video with YOLO26 + ByteTrack, then fine-tuning on KITTI and exporting to ONNX.

I also implemented IoU, NMS and mAP by hand to check them against the library versions (`yolo_utils.py`).

## Run

Open `yolo_detection.ipynb` in Colab with a GPU. Set `SMOKE_TEST = True` for a quick run.

```bash
pip install -r requirements.txt
pytest
```

## Results

| model | mAP50 | mAP50-95 | latency T4 | latency CPU (onnx) |
|---|---|---|---|---|
| YOLO26n KITTI | | | | |

License is AGPL-3.0 because of Ultralytics. KITTI is CC BY-NC-SA 3.0.
