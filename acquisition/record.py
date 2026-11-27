import csv
import serial
import time
from pathlib import Path

PORT = "/dev/cu.usbserial-110"
BAUD = 115200


def get_next_filename(folder: Path):

    folder.mkdir(parents=True, exist_ok=True)

    existing = sorted(folder.glob("condition_*.csv"))

    if not existing:
        return folder / "condition_001.csv"

    last = int(existing[-1].stem.split("_")[1])

    return folder / f"condition_{last + 1:03}.csv"


def record_condition(ser, filename, duration, condition_number):

    print(f"\nRecording Condition {condition_number}...")
    print(f"Duration: {duration} seconds\n")

    start = time.time()
    samples = 0
    invalid_samples = 0

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            "ax",
            "ay",
            "az",
            "temperature"
        ])

        while time.time() - start < duration:

            line = ser.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            parts = line.split(",")

            # ESP32 should send:
            # ax, ay, az, temperature

            if len(parts) != 4:
                invalid_samples += 1
                continue

            try:
                ax = float(parts[0])
                ay = float(parts[1])
                az = float(parts[2])
                temperature = float(parts[3])

            except ValueError:
                invalid_samples += 1
                continue

            timestamp = time.time() - start

            writer.writerow([
                timestamp,
                ax,
                ay,
                az,
                temperature
            ])

            samples += 1

    print("\nRecording Complete!")
    print(f"Samples collected: {samples}")
    print(f"Invalid samples skipped: {invalid_samples}")
    print(f"Saved to: {filename}")


def main():

    print("=" * 45)
    print("          DATA COLLECTION SYSTEM")
    print("=" * 45)

    project_root = Path(__file__).resolve().parent.parent

    save_folder = project_root / "data" / "healthy"

    print("\nConnecting to ESP32...")

    ser = serial.Serial(PORT, BAUD, timeout=1)

    time.sleep(2)

    print("ESP32 connected.")

    condition_number = 1

    while True:

        print("\n" + "-" * 45)
        print(f"CONDITION {condition_number}")
        print("-" * 45)

        duration = float(
            input("Recording duration (seconds): ")
        )

        start = input(
            "Start recording? (y/n): "
        ).strip().lower()

        if start != "y":
            print("Recording cancelled.")
            break

        filename = get_next_filename(save_folder)

        record_condition(
            ser,
            filename,
            duration,
            condition_number
        )

        choice = input(
            "\nRecord next condition? (y/n): "
        ).strip().lower()

        if choice == "y":

            condition_number += 1

        else:

            print("\nData collection finished.")
            break

    ser.close()

    print("\nESP32 disconnected.")
    print("=" * 45)


if __name__ == "__main__":
    main()