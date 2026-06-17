from pioneer_sdk import Pioneer
import time

mini = Pioneer()

while True:
    array_of_coordinates = mini.get_local_position_lps()

    if array_of_coordinates:
        print(f'x={array_of_coordinates[0]} , y={array_of_coordinates[1]}, z={array_of_coordinates[2]}')

    time.sleep(2)