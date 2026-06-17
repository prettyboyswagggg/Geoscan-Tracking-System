import threading
import time
from typing import Callable
from ultralytics import YOLOWorld


class DetectionEngine:
    def __init__(self, model_path: str) -> None:
        self._model_path = model_path
        self.model: YOLOWorld | None = None
        self._classes: list[str] = []
        self._boxes: list[tuple] = []
        self._lock = threading.Lock()
        self._running = False
        self._frame_getter: Callable | None = None
        self._on_update: Callable | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def active_classes(self) -> list[str]:
        return list(self._classes)

    def load(self) -> None:
        self.model = YOLOWorld(self._model_path)

    def start(self, frame_getter: Callable) -> None:
        self._frame_getter = frame_getter
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def set_update_callback(self, callback: Callable) -> None:
        self._on_update = callback

    def _loop(self) -> None:
        while self._running:
            if self._frame_getter and self.model and self._classes:
                frame = self._frame_getter()
                if frame is not None:
                    try:
                        results = self.model.predict(frame, conf=0.25, verbose=False)
                        boxes: list[tuple] = []
                        if results[0].boxes is not None:
                            for box in results[0].boxes:
                                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                                conf = float(box.conf[0])
                                cls_id = int(box.cls[0])
                                label = f"{results[0].names[cls_id]} {conf:.2f}"
                                boxes.append((x1, y1, x2, y2, label))
                        with self._lock:
                            self._boxes = boxes
                        if self._on_update:
                            self._on_update(len(boxes), list(self._classes))
                    except Exception:
                        pass
            elif not self._classes:
                with self._lock:
                    self._boxes = []
            time.sleep(0.05)

    def set_classes(self, classes: list[str]) -> None:
        if self.model is None:
            return
        self.model.set_classes(classes)
        self._classes = list(classes)
        with self._lock:
            self._boxes = []

    def reset(self) -> None:
        self._classes = []
        with self._lock:
            self._boxes = []

    def get_boxes(self) -> list[tuple]:
        with self._lock:
            return list(self._boxes)

    def stop(self) -> None:
        self._running = False
