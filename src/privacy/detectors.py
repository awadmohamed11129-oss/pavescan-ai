"""CPU adapters for OpenCV Zoo models, pinned in models.py.

LPD/YOLOX decoding adapted from OpenCV Zoo at REVISION in models.py.
Apache-2.0; original notices in licenses/. NMS uses xywh, per OpenCV's API.
"""

from itertools import product

import cv2
import numpy as np

from .models import model_path


def keep_boxes(boxes, scores, threshold, overlap=0.4):
    wh = boxes.copy()
    wh[:, 2:] -= wh[:, :2]
    indices = cv2.dnn.NMSBoxes(wh.tolist(), scores.tolist(), threshold, overlap)
    return np.asarray(indices, dtype=int).reshape(-1)


class PlateDetector:
    def __init__(self):
        self.net = cv2.dnn.readNet(model_path("plate"))
        self.priors = {}

    def detect(self, image):
        h, w = image.shape[:2]
        if (w, h) not in self.priors:
            sizes = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
            fh, fw = int((h + 1) / 2) // 2, int((w + 1) / 2) // 2
            anchors = []
            for step, minimums in zip((8, 16, 32, 64), sizes):
                fh, fw = fh // 2, fw // 2
                for i, j, size in product(range(fh), range(fw), minimums):
                    anchors.append(
                        [(j + 0.5) * step / w, (i + 0.5) * step / h, size / w, size / h]
                    )
            # Only retain the current input shape; arbitrary folder sizes stay bounded.
            self.priors = {(w, h): np.asarray(anchors, dtype=np.float32)}
        priors = self.priors[(w, h)]
        self.net.setInput(cv2.dnn.blobFromImage(image))
        loc, conf, iou = self.net.forward(["loc", "conf", "iou"])
        count = len(priors)
        if (
            loc.shape != (count, 14)
            or conf.shape != (count, 2)
            or iou.shape != (count, 1)
        ):
            raise RuntimeError(
                "Plate network returned invalid output shapes; refusing publication"
            )
        if not all(np.isfinite(values).all() for values in (loc, conf, iou)):
            raise RuntimeError(
                "Plate network returned non-finite output; refusing publication"
            )
        if (
            conf.min() < 0
            or conf.max() > 1
            or not np.allclose(conf.sum(axis=1), 1, rtol=0, atol=1e-5)
        ):
            raise RuntimeError(
                "Plate network returned invalid class probabilities; refusing publication"
            )
        scores = np.sqrt(conf[:, 1] * np.clip(iou[:, 0], 0, 1))
        selected = scores >= 0.35
        loc, priors, scores = loc[selected], priors[selected], scores[selected]
        if not len(scores):
            return []
        corners = np.stack(
            [
                (priors[:, :2] + loc[:, i : i + 2] * 0.1 * priors[:, 2:]) * (w, h)
                for i in (4, 6, 10, 12)
            ],
            axis=1,
        )
        boxes = np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
        return [(boxes[i], float(scores[i])) for i in keep_boxes(boxes, scores, 0.35)]


class VehicleDetector:
    """COCO YOLOX-S: cars/motorcycles/buses/trucks and pedestrian head fallback."""

    def __init__(self):
        self.net = cv2.dnn.readNet(model_path("vehicle"))
        grids, strides = [], []
        for stride in (8, 16, 32):
            x, y = np.meshgrid(np.arange(640 // stride), np.arange(640 // stride))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full((x.size, 1), stride))
        self.grid = np.concatenate(grids)
        self.stride = np.concatenate(strides)

    def detect(self, image):
        h, w = image.shape[:2]
        scale = min(640 / w, 640 / h)
        rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (rw, rh))
        canvas = np.full((640, 640, 3), 114, dtype=np.float32)
        canvas[:rh, :rw] = resized
        self.net.setInput(cv2.dnn.blobFromImage(canvas))
        predictions = self.net.forward(self.net.getUnconnectedOutLayersNames())[0][0]
        centres = (predictions[:, :2] + self.grid) * self.stride
        sizes = np.exp(predictions[:, 2:4]) * self.stride
        boxes = np.concatenate((centres - sizes / 2, centres + sizes / 2), axis=1)
        probabilities = predictions[:, 4:5] * predictions[:, 5:]
        scores, classes = probabilities.max(axis=1), probabilities.argmax(axis=1)
        result = []
        for category in (0, 2, 3, 5, 7):
            selected = (classes == category) & (scores >= 0.3)
            candidates, confidence = boxes[selected], scores[selected]
            for i in keep_boxes(candidates, confidence, 0.3):
                box = candidates[i].copy()
                box[[0, 2]] *= w / rw
                box[[1, 3]] *= h / rh
                result.append((box, float(confidence[i]), category))
        return result
