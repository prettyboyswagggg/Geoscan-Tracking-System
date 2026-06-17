import tkinter as tk
from tkinter import ttk
import threading
import time
import cv2
from PIL import Image, ImageTk

from drone import DroneController
from detection import DetectionEngine
import translator


class DroneApp:
    def __init__(self, root: tk.Tk, drone: DroneController, engine: DetectionEngine) -> None:
        self.root = root
        self.drone = drone
        self.engine = engine

        self.root.title("Pioneer Mini — Управление и детекция")
        self.root.configure(bg="#c8ccd4")
        self.root.resizable(False, False)

        self.running = True
        self.status_var = tk.StringVar(value="Инициализация...")

        self.engine.set_update_callback(self._on_detection_update)
        self.drone.set_emergency_callback(self.set_status)
        self.root.report_callback_exception = self._handle_tk_exception

        self._build_ui()
        self._update_canvas()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        BG          = "#c8ccd4"
        TEXT        = "#1a1a1d"
        STATUS      = "#1d6f42"
        ENTRY_BG    = "#ffffff"
        ENTRY_FG    = "#1a1a1d"
        ENTRY_BORDER= "#8a8e96"

        FONT_FAMILY = "Helvetica"
        F_STATUS = (FONT_FAMILY, 17, "bold")
        F_LABEL  = (FONT_FAMILY, 16)
        F_ENTRY  = (FONT_FAMILY, 16)
        F_BTN    = (FONT_FAMILY, 17, "bold")
        F_BTN_SM = (FONT_FAMILY, 15, "bold")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "App.TButton",
            font=F_BTN,
            padding=(10, 10),
            borderwidth=0,
            focusthickness=0,
            relief="flat",
        )

        palette = {
            "Green":  ("#2e9e4f", "#258a42", "#ffffff"),
            "Blue":   ("#0a84ff", "#0066cc", "#ffffff"),
            "Purple": ("#9747e0", "#7e35c0", "#ffffff"),
            "Orange": ("#e88a18", "#c8730a", "#ffffff"),
            "Red":    ("#e23b30", "#bf2820", "#ffffff"),
            "Neutral":("#8a8e96", "#6c7077", "#ffffff"),
        }
        for name, (bg_c, hover_c, fg_c) in palette.items():
            style_name = f"{name}.App.TButton"
            style.configure(style_name, foreground=fg_c, background=bg_c)
            style.map(
                style_name,
                background=[("active", hover_c), ("pressed", hover_c)],
                foreground=[("disabled", "#cccccc")],
            )

        for name in palette:
            style.configure(
                f"{name}.Small.TButton",
                font=F_BTN_SM,
                padding=(12, 6),
                foreground=palette[name][2],
                background=palette[name][0],
                borderwidth=0,
                focusthickness=0,
                relief="flat",
            )
            style.map(
                f"{name}.Small.TButton",
                background=[("active", palette[name][1]),
                            ("pressed", palette[name][1])],
            )

        self.canvas = tk.Canvas(
            self.root, width=640, height=480, bg="#1e1e2e",
            highlightthickness=1, highlightbackground="#6c7077",
        )
        self.canvas.pack(padx=16, pady=(16, 10))

        tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=BG, fg=STATUS,
            font=F_STATUS,
            anchor="w",
        ).pack(fill=tk.X, padx=16, pady=(0, 6))

        q_frame = tk.Frame(self.root, bg=BG)
        q_frame.pack(fill=tk.X, padx=16, pady=(8, 4))

        tk.Label(
            q_frame, text="Найти объект:", bg=BG, fg=TEXT, font=F_LABEL,
        ).pack(side=tk.LEFT)

        self.query_entry = tk.Entry(
            q_frame, width=22, font=F_ENTRY,
            bg=ENTRY_BG, fg=ENTRY_FG, insertbackground=ENTRY_FG,
            relief=tk.SOLID, bd=1,
            highlightthickness=1,
            highlightbackground=ENTRY_BORDER,
            highlightcolor="#0a84ff",
        )
        self.query_entry.pack(side=tk.LEFT, padx=10, ipady=6)
        self.query_entry.bind("<Return>", lambda _: self._apply_detection())

        ttk.Button(
            q_frame, text="Поиск", command=self._apply_detection,
            style="Blue.Small.TButton",
        ).pack(side=tk.LEFT)

        ttk.Button(
            q_frame, text="Сбросить", command=self._reset_detection,
            style="Neutral.Small.TButton",
        ).pack(side=tk.LEFT, padx=8)

        btn_frame = tk.Frame(self.root, bg=BG)
        btn_frame.pack(pady=(10, 16))

        buttons = [
            ("Запустить моторы", "Green.App.TButton",  self._arm),
            ("Взлёт / +1 м",     "Blue.App.TButton",   self._takeoff_or_up),
            ("Снизиться на 1 м", "Purple.App.TButton", self._go_down),
            ("Плавная посадка",  "Orange.App.TButton", self._land),
            ("Стоп моторы",      "Red.App.TButton",    self._disarm),
        ]
        for idx, (text, style_name, cmd) in enumerate(buttons[:-1]):
            row, col = divmod(idx, 2)
            ttk.Button(
                btn_frame, text=text, command=cmd,
                style=style_name, width=18,
            ).grid(row=row, column=col, padx=7, pady=5, ipady=6)

        last_text, last_style, last_cmd = buttons[-1]
        ttk.Button(
            btn_frame, text=last_text, command=last_cmd,
            style=last_style, width=39,
        ).grid(row=2, column=0, columnspan=2, padx=7, pady=5, ipady=6)

    def _update_canvas(self) -> None:
        frame = self.drone.get_latest_frame()

        if frame is not None:
            self._draw_overlay(
                frame,
                boxes=self.engine.get_boxes(),
                battery_pct=self.drone.battery_pct,
            )
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((640, 480), Image.BILINEAR)
            photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            self.canvas.image = photo

        if self.running:
            self.root.after(33, self._update_canvas)

    def _draw_overlay(
        self,
        frame,
        boxes: list[tuple],
        battery_pct: float | None,
    ) -> None:
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thick = 1

        if battery_pct is not None:
            if battery_pct > 50:
                bat_color = (0, 220, 0)
            elif battery_pct > 20:
                bat_color = (0, 255, 255)
            else:
                bat_color = (0, 0, 220)
            bat_text = f"BAT: {battery_pct:.0f}%"
            (tw, th), _ = cv2.getTextSize(bat_text, font, scale, thick)
            x = w - tw - 14
            cv2.rectangle(frame, (x - 6, 6), (w - 8, th + 16), (0, 0, 0), -1)
            cv2.putText(frame, bat_text, (x, th + 10), font, scale, bat_color, thick, cv2.LINE_AA)

        tracking = self.drone.is_tracking
        for i, (x1, y1, x2, y2, label) in enumerate(boxes):
            color = (0, 165, 255) if (i == 0 and tracking) else (0, 230, 80)
            thickness = 3 if (i == 0 and tracking) else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 4),
                font, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
            )

        if self.drone.is_flying:
            if tracking:
                mode_text, mode_color = "TRACKING", (0, 165, 255)
            else:
                mode_text, mode_color = "SCANNING", (0, 220, 80)
            (tw, th), _ = cv2.getTextSize(mode_text, font, 0.7, 2)
            cv2.rectangle(frame, (8, h - th - 18), (tw + 18, h - 8), (0, 0, 0), -1)
            cv2.putText(frame, mode_text, (12, h - 12), font, 0.7, mode_color, 2, cv2.LINE_AA)

    def _handle_tk_exception(self, exc_type, exc_val, exc_tb) -> None:
        import traceback
        traceback.print_exception(exc_type, exc_val, exc_tb)
        self.set_status(f"Критическая ошибка: {exc_val} — аварийная посадка...")
        threading.Thread(target=self.drone.emergency_land, daemon=True).start()

    def set_status(self, msg: str) -> None:
        try:
            self.root.after(0, self.status_var.set, msg)
        except Exception:
            pass

    def _on_detection_update(self, n_boxes: int, classes: list[str]) -> None:
        if self.drone.is_tracking:
            self.set_status(f"Слежение: {', '.join(classes)} ({n_boxes} объект(ов))")
        elif n_boxes:
            self.set_status(f"Найдено {n_boxes} объект(ов): {', '.join(classes)}")
        else:
            self.set_status(f"Сканирование: не найдено — {', '.join(classes)}")

    def _apply_detection(self) -> None:
        query = self.query_entry.get().strip()
        if not query:
            return
        if not self.engine.is_loaded:
            self.set_status("Модель ещё загружается, подождите...")
            return
        self.set_status("Перевод запроса...")
        threading.Thread(target=self._apply_detection_async, args=(query,), daemon=True).start()

    def _apply_detection_async(self, query: str) -> None:
        classes, pretty = translator.translate_to_classes(query)
        if not classes:
            self.set_status("Не удалось распознать классы")
            return
        try:
            self.engine.set_classes(classes)
        except Exception as exc:
            self.set_status(f"Ошибка детекции: {exc}")
            return
        label = f"{query} → {pretty}" if pretty.lower() != query.lower() else query
        self.set_status(f"Ищем: {label}")

    def _reset_detection(self) -> None:
        self.engine.reset()
        self.set_status("Детекция сброшена")

    def _arm(self) -> None:
        if not self.drone.is_connected:
            self.set_status("Дрон не подключён")
            return
        self.drone.arm()
        self.set_status("Моторы запущены")

    def _takeoff_or_up(self) -> None:
        if not self.drone.is_connected:
            self.set_status("Дрон не подключён")
            return
        if self.drone.is_flying:
            self.drone.go_up(1.0)
            self.set_status("Подъём на 1 м...")
        else:
            self.drone.takeoff()
            self.set_status("Взлёт на 1 м... После стабилизации начнётся сканирование (оборот ~30 с)")

    def _go_down(self) -> None:
        if not self.drone.is_connected:
            self.set_status("Дрон не подключён")
            return
        if not self.drone.is_flying:
            self.set_status("Дрон не в воздухе")
            return
        self.drone.go_down(1.0)
        self.set_status("Снижение на 1 м...")

    def _land(self) -> None:
        if not self.drone.is_connected:
            self.set_status("Дрон не подключён")
            return
        self.drone.land()
        self.set_status("Плавная посадка...")

    def _disarm(self) -> None:
        if not self.drone.is_connected:
            self.set_status("Дрон не подключён")
            return
        self.drone.disarm()
        self.set_status("Моторы остановлены")

    def _on_close(self) -> None:
        self.running = False
        self.engine.stop()
        self.drone.close()
        time.sleep(0.2)
        self.root.destroy()
