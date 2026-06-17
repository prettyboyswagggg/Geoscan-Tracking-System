from pioneer_sdk import Pioneer
import time

mini = Pioneer()

while True:
    battery_voltage = mini.get_battery_status()

    if battery_voltage is not None:
        print("Напряжение батареи:", battery_voltage, "В")

        if battery_voltage < 3.6:
            mini.led_control(led_id=255, r=0.1, g=0, b=0)
        elif battery_voltage < 4.0:
            mini.led_control(led_id=255, r=0.1, g=0.1, b=0)
        elif battery_voltage <= 4.2:
            mini.led_control(led_id=255, r=0, g=0.1, b=0)

    time.sleep(2)