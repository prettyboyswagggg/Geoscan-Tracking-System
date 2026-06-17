import atexit
import tkinter as tk
import threading

from drone import DroneController
from detection import DetectionEngine
from ui import DroneApp
import translator


def main() -> None:
    drone = DroneController()
    engine = DetectionEngine("yolov8s-worldv2.pt")

    atexit.register(drone.emergency_land)

    root = tk.Tk()
    app = DroneApp(root, drone, engine)

    def _init() -> None:
        app.set_status("Загрузка YOLO-World s (может занять минуту)...")
        engine.load()
        translator.ensure_ready(app.set_status)
        app.set_status("Подключение к дрону...")
        try:
            drone.connect()
            drone.start()
            engine.start(drone.get_latest_frame)
            drone.set_box_getter(engine.get_boxes)
            app.set_status("Подключено. Готов к работе.")
        except Exception as exc:
            app.set_status(f"Ошибка подключения: {exc}")

    threading.Thread(target=_init, daemon=True).start()

    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nПрерывание — выполняется аварийная посадка...")
        drone.emergency_land()
    except Exception as exc:
        print(f"Критическая ошибка: {exc} — выполняется аварийная посадка...")
        drone.emergency_land()


if __name__ == "__main__":
    main()
