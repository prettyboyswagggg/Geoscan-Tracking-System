from pioneer_sdk import Pioneer
import time

mini = Pioneer()

while True:
    distance = mini.get_dist_sensor_data()

    if distance is not None:
        print(f'Расстояние: {distance:.2f} м')

    time.sleep(2)