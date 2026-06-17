import tkinter as tk
import threading
import time
import cv2
from PIL import Image, ImageTk
from pioneer_sdk import Pioneer, Camera
from ultralytics import YOLOWorld


class DroneApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Pioneer Mini — Управление и детекция")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(False, False)

        self.running = True
        self.pioneer_mini: Pioneer | None = None
        self.camera: Camera | None = None
        self.model: YOLOWorld | None = None


        self._latest_frame = None
        self._frame_lock = threading.Lock()


        self._detect_classes: list[str] = []
        self._latest_boxes: list[tuple] = []
        self._boxes_lock = threading.Lock()

        self._build_ui()

        threading.Thread(target=self._load_model_and_connect, daemon=True).start()
        threading.Thread(target=self._video_loop, daemon=True).start()
        threading.Thread(target=self._detection_loop, daemon=True).start()

        self._update_canvas()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)



    def _build_ui(self) -> None:
        BG = "#1e1e2e"

        self.canvas = tk.Canvas(
            self.root, width=640, height=480, bg="#000", highlightthickness=0
        )
        self.canvas.pack(padx=10, pady=(10, 4))

        self.status_var = tk.StringVar(value="Инициализация...")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=BG,
            fg="#a6e3a1",
            font=("Segoe UI", 10),
            anchor="w",
        ).pack(fill=tk.X, padx=10)

        # Строка поиска объектов
        q_frame = tk.Frame(self.root, bg=BG)
        q_frame.pack(fill=tk.X, padx=10, pady=6)

        tk.Label(
            q_frame, text="Найти объект:", bg=BG, fg="white", font=("Segoe UI", 10)
        ).pack(side=tk.LEFT)

        self.query_entry = tk.Entry(
            q_frame,
            width=28,
            font=("Segoe UI", 10),
            bg="#313244",
            fg="white",
            insertbackground="white",
            relief=tk.FLAT,
            bd=4,
        )
        self.query_entry.pack(side=tk.LEFT, padx=6)
        self.query_entry.bind("<Return>", lambda _: self._apply_detection())

        tk.Button(
            q_frame,
            text="Поиск",
            command=self._apply_detection,
            bg="#89b4fa",
            fg="#1e1e2e",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=8,
            cursor="hand2",
        ).pack(side=tk.LEFT)

        tk.Button(
            q_frame,
            text="Сбросить",
            command=self._reset_detection,
            bg="#585b70",
            fg="white",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            padx=8,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=4)


        btn_frame = tk.Frame(self.root, bg=BG)
        btn_frame.pack(pady=(2, 10))

        buttons = [
            ("Запустить моторы", "#a6e3a1", "#1e1e2e", self._arm),
            ("Взлёт на 1 метр",  "#89b4fa", "#1e1e2e", self._takeoff),
            ("Плавная посадка",  "#fab387", "#1e1e2e", self._land),
            ("Стоп моторы",      "#f38ba8", "#1e1e2e", self._disarm),
        ]

        for idx, (text, bg, fg, cmd) in enumerate(buttons):
            row, col = divmod(idx, 2)
            tk.Button(
                btn_frame,
                text=text,
                command=cmd,
                bg=bg,
                fg=fg,
                width=20,
                height=2,
                font=("Segoe UI", 11, "bold"),
                relief=tk.FLAT,
                cursor="hand2",
            ).grid(row=row, column=col, padx=5, pady=3)


    def _load_model_and_connect(self) -> None:
        self._set_status("Загрузка YOLO-World s (может занять минуту)...")
        self.model = YOLOWorld("yolov8s-worldv2.pt")

        self._set_status("Подключение к дрону...")
        try:
            self.pioneer_mini = Pioneer()
            time.sleep(3)
            self.camera = Camera()
            self._set_status("Подключено. Готов к работе.")
        except Exception as exc:
            self._set_status(f"Ошибка подключения: {exc}")


    def _video_loop(self) -> None:
        while self.running:
            if self.camera is not None:
                frame = self.camera.get_cv_frame()
                if frame is not None:
                    with self._frame_lock:
                        self._latest_frame = frame
            time.sleep(0.033)



    def _detection_loop(self) -> None:
        while self.running:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame.copy()

            if frame is not None and self.model is not None and self._detect_classes:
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
                    with self._boxes_lock:
                        self._latest_boxes = boxes
                    n = len(boxes)
                    status = (
                        f"Найдено {n} объект(ов): {', '.join(self._detect_classes)}"
                        if n
                        else f"Не найдено: {', '.join(self._detect_classes)}"
                    )
                    self._set_status(status)
                except Exception as exc:
                    self._set_status(f"Ошибка детекции: {exc}")
            elif not self._detect_classes:
                with self._boxes_lock:
                    self._latest_boxes = []

            time.sleep(0.05)


    def _update_canvas(self) -> None:
        frame = None
        with self._frame_lock:
            if self._latest_frame is not None:
                frame = self._latest_frame.copy()

        if frame is not None:

            with self._boxes_lock:
                boxes = list(self._latest_boxes)

            for x1, y1, x2, y2, label in boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 80), 2)
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
                )
                cv2.rectangle(
                    frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 230, 80), -1
                )
                cv2.putText(
                    frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
                )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((640, 480), Image.BILINEAR)
            photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            self.canvas.image = photo  # удерживаем ссылку от GC

        if self.running:
            self.root.after(33, self._update_canvas)



    def _set_status(self, msg: str) -> None:
        try:
            self.root.after(0, self.status_var.set, msg)
        except Exception:
            pass

    def _apply_detection(self) -> None:
        query = self.query_entry.get().strip()
        if not query:
            return
        if self.model is None:
            self._set_status("Модель ещё загружается, подождите...")
            return
        classes = [c.strip() for c in query.replace(",", " ").split() if c.strip()]
        self.model.set_classes(classes)
        self._detect_classes = classes
        with self._boxes_lock:
            self._latest_boxes = []
        self._set_status(f"Ищем: {', '.join(classes)}")

    def _reset_detection(self) -> None:
        self._detect_classes = []
        with self._boxes_lock:
            self._latest_boxes = []
        self._set_status("Детекция сброшена")



    def _arm(self) -> None:
        if not self.pioneer_mini:
            self._set_status("Дрон не подключён")
            return
        threading.Thread(target=self.pioneer_mini.arm, daemon=True).start()
        self._set_status("Моторы запущены")

    def _takeoff(self) -> None:
        if not self.pioneer_mini:
            self._set_status("Дрон не подключён")
            return

        def _do() -> None:
            self.pioneer_mini.arm()
            time.sleep(1)
            self.pioneer_mini.takeoff()
            self._set_status("Завис на 1 м")

        threading.Thread(target=_do, daemon=True).start()
        self._set_status("Взлёт на 1 м...")

    def _land(self) -> None:
        if not self.pioneer_mini:
            self._set_status("Дрон не подключён")
            return
        threading.Thread(target=self.pioneer_mini.land, daemon=True).start()
        self._set_status("Плавная посадка...")

    def _disarm(self) -> None:
        if not self.pioneer_mini:
            self._set_status("Дрон не подключён")
            return
        threading.Thread(target=self.pioneer_mini.disarm, daemon=True).start()
        self._set_status("Моторы остановлены")



    def _on_close(self) -> None:
        self.running = False
        time.sleep(0.2)
        try:
            if self.pioneer_mini:
                self.pioneer_mini.disarm()
                self.pioneer_mini.close_connection()
                del self.pioneer_mini
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DroneApp(root)
    root.mainloop()
