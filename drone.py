import math
import threading
import time
from typing import Callable
from pioneer_sdk import Pioneer, Camera

# Порог последовательных сбоев телеметрии для объявления потери связи
_TELEMETRY_FAIL_LIMIT = 3

# Угловая скорость сканирования
_SCAN_YAW_RATE = 2 * math.pi / 60

# Скорость изменения высоты
_ALTITUDE_SPEED = 0.3

# P-регулятор удержания позиции относительно стартовой точки сканирования.
# Цель — пока дрон крутится вокруг своей оси, активно возвращать его в home,
# компенсируя боковой дрейф от инерции вращения и шума оптического потока.
_HOVER_PERIOD = 0.1          # период цикла ховера,
_POS_KP = 0.6                # коэффициент P (м/с на метр ошибки)
_POS_MAX_SPEED = 0.4         # максимальная корректирующая скорость, м/с
_POS_DEADBAND = 0.15         # мёртвая зона по позиции, м (против шума LPS)
_FLOW_MIN_QUALITY = 50       # минимальное качество оптического потока (0–255)

# Режим слежения за объектом
_TRACKING_TIMEOUT  = 2.0     # с без детекции → возврат к сканированию
_TRACK_YAW_KP      = 0.003   # рад/с на пиксель (центрирование по горизонтали)
_TRACK_YAW_KD      = 0.0008
_TRACK_VZ_KP       = 0.002   # м/с на пиксель (центрирование по вертикали)
_TRACK_VZ_KD       = 0.0004
_TRACK_VY_KP       = 1.5     # м/с на единицу ошибки площади (дистанция)
_TRACK_VY_KD       = 0.3
_TRACK_TARGET_AREA = 0.40    # целевая доля кадра по площади (≈ 1 м до человека)
_TRACK_MAX_YAW     = 0.6     # рад/с
_TRACK_MAX_VZ      = 0.25    # м/с
_TRACK_MAX_VY      = 0.3     # м/с
_TRACK_DEAD_YAW    = 15      # пикс., мёртвая зона рыскания
_TRACK_DEAD_VZ     = 15      # пикс., мёртвая зона высоты
_TRACK_DEAD_AREA   = 0.02    # мёртвая зона дистанции (±2% от целевой)

_TRACK_FORWARD_SIGN = 1.0
_TRACK_ALLOW_BACKWARD = False


class DroneController:
    def __init__(self) -> None:
        self.pioneer: Pioneer | None = None
        self.camera: Camera | None = None
        self._running = False

        self._latest_frame = None
        self._frame_lock = threading.Lock()

        self._battery_pct: float | None = None
        self._position: tuple[float, float, float] | None = None
        self._telemetry_lock = threading.Lock()

        self._telemetry_fail_count: int = 0
        self._is_flying: bool = False

        self._hover_active: bool = False

        self._closed = False
        self._emergency_in_progress = False

        self._on_emergency: Callable[[str], None] | None = None

        self._vz_override: float = 0.0
        self._vz_override_lock = threading.Lock()

        self._box_getter: Callable | None = None
        self._tracking_mode: bool = False

    @property
    def is_connected(self) -> bool:
        return self.pioneer is not None

    @property
    def is_flying(self) -> bool:
        return self._is_flying

    @property
    def is_tracking(self) -> bool:
        return self._tracking_mode

    def set_emergency_callback(self, callback: Callable[[str], None]) -> None:
        self._on_emergency = callback

    def set_box_getter(self, getter: Callable) -> None:
        self._box_getter = getter

    def connect(self) -> None:
        self.pioneer = Pioneer()
        time.sleep(3)
        self.camera = Camera()

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._video_loop, daemon=True).start()
        threading.Thread(target=self._telemetry_loop, daemon=True).start()
        threading.Thread(target=self._hover_loop, daemon=True).start()

    def _video_loop(self) -> None:
        while self._running:
            if self.camera is not None:
                frame = self.camera.get_cv_frame()
                if frame is not None:
                    with self._frame_lock:
                        self._latest_frame = frame
                else:
                    time.sleep(0.005)
            else:
                time.sleep(0.01)

    def _telemetry_loop(self) -> None:
        while self._running:
            if self.pioneer is not None:
                try:
                    self._poll_battery()
                    self._poll_position()
                    self._telemetry_fail_count = 0
                except Exception:
                    self._telemetry_fail_count += 1
                    if self._telemetry_fail_count >= _TELEMETRY_FAIL_LIMIT:
                        self._trigger_emergency("Потеря связи с дроном! Аварийная посадка...")
            time.sleep(2)

    def _hover_loop(self) -> None:
        home_ned = None
        flow_x = flow_y = 0.0
        home_set = False
        yaw_err_old = vz_err_old = vy_err_old = 0.0
        last_seen = 0.0

        while self._running:
            if self._hover_active and self.pioneer and self._is_flying:

                boxes = self._box_getter() if self._box_getter else []
                if boxes:
                    last_seen = time.time()
                    self._tracking_mode = True
                elif self._tracking_mode and time.time() - last_seen > _TRACKING_TIMEOUT:
                    self._tracking_mode = False
                    home_set = False
                    home_ned = None
                    flow_x = flow_y = 0.0
                    yaw_err_old = vz_err_old = vy_err_old = 0.0

                with self._vz_override_lock:
                    vz_manual = self._vz_override

                if self._tracking_mode and boxes:
                    x1, y1, x2, y2, _ = boxes[0]
                    frame = self.get_latest_frame()
                    if frame is None:
                        time.sleep(_HOVER_PERIOD)
                        continue
                    fh, fw = frame.shape[:2]

                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    yaw_err = cx - fw / 2.0
                    if abs(yaw_err) < _TRACK_DEAD_YAW:
                        yaw_err = 0.0
                    yaw_u = _TRACK_YAW_KP * yaw_err - _TRACK_YAW_KD * (yaw_err - yaw_err_old)
                    yaw_err_old = yaw_err
                    vr = max(-_TRACK_MAX_YAW, min(_TRACK_MAX_YAW, yaw_u))

                    # Высота: центрируем объект по вертикали
                    vz_err = fh / 2.0 - cy
                    if abs(vz_err) < _TRACK_DEAD_VZ:
                        vz_err = 0.0
                    vz_u = _TRACK_VZ_KP * vz_err - _TRACK_VZ_KD * (vz_err - vz_err_old)
                    vz_err_old = vz_err
                    vz = vz_manual if vz_manual != 0.0 else max(-_TRACK_MAX_VZ, min(_TRACK_MAX_VZ, vz_u))
                    bbox_area  = (x2 - x1) * (y2 - y1)
                    frame_area = fw * fh
                    area_ratio = bbox_area / frame_area if frame_area > 0 else 0.0
                    vy_err = _TRACK_TARGET_AREA - area_ratio  # >0 → слишком далеко → вперёд
                    if abs(vy_err) < _TRACK_DEAD_AREA:
                        vy_err = 0.0
                    vy_u = _TRACK_VY_KP * vy_err - _TRACK_VY_KD * (vy_err - vy_err_old)
                    vy_err_old = vy_err
                    vy = max(-_TRACK_MAX_VY, min(_TRACK_MAX_VY, vy_u))
                    if not _TRACK_ALLOW_BACKWARD:
                        vy = max(0.0, vy)
                    vy_cmd = _TRACK_FORWARD_SIGN * vy

                    try:
                        self.pioneer.set_manual_speed_body_fixed(0, vy_cmd, vz, vr)
                    except Exception:
                        pass

                elif self._tracking_mode:
                    try:
                        self.pioneer.set_manual_speed_body_fixed(0, 0, vz_manual, 0)
                    except Exception:
                        pass

                else:
                    if not home_set:
                        self.pioneer.get_optical_data()
                        ned = self.pioneer.get_local_position_lps(get_last_received=True)
                        home_ned = (ned[0], ned[1]) if ned else None
                        flow_x = flow_y = 0.0
                        home_set = True
                        time.sleep(_HOVER_PERIOD)
                        continue

                    ned = self.pioneer.get_local_position_lps(get_last_received=True)

                    if ned and home_ned:
                        err_north = ned[0] - home_ned[0]
                        err_east  = ned[1] - home_ned[1]
                        if abs(err_north) < _POS_DEADBAND:
                            err_north = 0.0
                        if abs(err_east) < _POS_DEADBAND:
                            err_east = 0.0
                        vx = max(-_POS_MAX_SPEED, min(_POS_MAX_SPEED, -_POS_KP * err_east))
                        vy = max(-_POS_MAX_SPEED, min(_POS_MAX_SPEED, -_POS_KP * err_north))
                        try:
                            self.pioneer.set_manual_speed(vx, vy, vz_manual, _SCAN_YAW_RATE)
                        except Exception:
                            pass
                    else:
                        flow = self.pioneer.get_optical_data()
                        if flow is not None and flow['quality'] > _FLOW_MIN_QUALITY:
                            alt = self.pioneer.get_dist_sensor_data(get_last_received=True) or 0.5
                            alt = max(0.1, min(5.0, alt))
                            flow_x += -flow['integrated_x'] * alt
                            flow_y += -flow['integrated_y'] * alt
                        vx = max(-_POS_MAX_SPEED, min(_POS_MAX_SPEED, -_POS_KP * flow_x))
                        vy = max(-_POS_MAX_SPEED, min(_POS_MAX_SPEED, -_POS_KP * flow_y))
                        try:
                            self.pioneer.set_manual_speed_body_fixed(vx, vy, vz_manual, _SCAN_YAW_RATE)
                        except Exception:
                            pass
            else:
                if home_set:
                    home_set = False
                    home_ned = None
                    flow_x = flow_y = 0.0

            time.sleep(_HOVER_PERIOD)

    def _poll_battery(self) -> None:
        voltage = self.pioneer.get_battery_status()
        if voltage is None:
            return
        pct = max(0.0, min(100.0, (voltage - 3.3) / 0.9 * 100))
        with self._telemetry_lock:
            self._battery_pct = pct
        self._update_led(voltage)

    def _poll_position(self) -> None:
        pos = self.pioneer.get_local_position_lps()
        if pos:
            with self._telemetry_lock:
                self._position = (float(pos[0]), float(pos[1]), float(pos[2]))

    def _update_led(self, voltage: float) -> None:
        if self.pioneer is None:
            return
        if voltage < 3.6:
            self.pioneer.led_control(led_id=255, r=0.1, g=0, b=0)
        elif voltage < 4.0:
            self.pioneer.led_control(led_id=255, r=0.1, g=0.1, b=0)
        else:
            self.pioneer.led_control(led_id=255, r=0, g=0.1, b=0)

    def _trigger_emergency(self, reason: str) -> None:
        """Вызывается из watchdog — уведомляет UI и запускает посадку."""
        if self._emergency_in_progress or self._closed:
            return
        if self._on_emergency:
            self._on_emergency(reason)
        threading.Thread(target=self.emergency_land, daemon=True).start()

    def emergency_land(self) -> None:
        """Плавная посадка с гарантированным закрытием соединения."""
        if self._emergency_in_progress or self._closed:
            return
        self._emergency_in_progress = True
        try:
            if self.pioneer and self._is_flying:
                self.pioneer.land()
                time.sleep(5)
        except Exception:
            pass
        finally:
            self.close()

    def get_latest_frame(self):
        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    @property
    def battery_pct(self) -> float | None:
        with self._telemetry_lock:
            return self._battery_pct

    @property
    def position(self) -> tuple[float, float, float] | None:
        with self._telemetry_lock:
            return self._position

    def arm(self) -> None:
        if self.pioneer:
            threading.Thread(target=self.pioneer.arm, daemon=True).start()

    def takeoff(self) -> None:
        if not self.pioneer:
            return
        self._is_flying = True
        self._hover_active = False

        def _do() -> None:
            self.pioneer.arm()
            time.sleep(1)
            self.pioneer.takeoff()
            time.sleep(5)
            self._hover_active = True

        threading.Thread(target=_do, daemon=True).start()

    def land(self) -> None:
        self._hover_active = False
        self._is_flying = False
        if self.pioneer:
            threading.Thread(target=self.pioneer.land, daemon=True).start()

    def go_up(self, meters: float = 1.0) -> None:
        threading.Thread(target=self._change_altitude, args=(meters,), daemon=True).start()

    def go_down(self, meters: float = 1.0) -> None:
        threading.Thread(target=self._change_altitude, args=(-meters,), daemon=True).start()

    def _change_altitude(self, delta: float) -> None:
        if not self._is_flying or not self.pioneer:
            return
        duration = abs(delta) / _ALTITUDE_SPEED
        vz = _ALTITUDE_SPEED if delta > 0 else -_ALTITUDE_SPEED
        with self._vz_override_lock:
            self._vz_override = vz
        time.sleep(duration)
        with self._vz_override_lock:
            self._vz_override = 0.0

    def disarm(self) -> None:
        self._hover_active = False
        self._is_flying = False
        if self.pioneer:
            threading.Thread(target=self.pioneer.disarm, daemon=True).start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._running = False
        try:
            if self.pioneer:
                self.pioneer.disarm()
                self.pioneer.close_connection()
        except Exception:
            pass
