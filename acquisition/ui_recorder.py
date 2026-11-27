
import csv
import math
import time
import uuid
from pathlib import Path

import serial
from serial import SerialException


BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_PORT = "/dev/cu.usbserial-110"
BAUD_RATE = 115200

COLUMNS = [
    "timestamp",
    "ax",
    "ay",
    "az",
    "temperature",
]


class RecordingError(Exception):
    """Raised when sensor recording cannot safely continue."""


def list_serial_ports():
    """Return available serial ports for the UI."""
    from serial.tools import list_ports

    return [
        {
            "device": port.device,
            "description": port.description,
        }
        for port in list_ports.comports()
    ]


def record_sensor_data(
    duration_seconds,
    machine_id,
    serial_port=DEFAULT_PORT,
    baud_rate=BAUD_RATE,
    output_dir=None,
    progress_callback=None,
):
    """Record ESP32 sensor readings and clean up failed attempts."""

    if duration_seconds <= 0:
        raise ValueError("Recording duration must be greater than zero.")

    if not machine_id or not machine_id.strip():
        raise ValueError("A machine ID is required.")

    if output_dir is None:
        output_dir = BASE_DIR / "data" / "machines" / machine_id
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Include microseconds and a random suffix to avoid filename collisions.
    filename = output_dir / (
        f"recording_{time.strftime('%Y%m%d_%H%M%S')}_"
        f"{time.time_ns() % 1_000_000:06d}_{uuid.uuid4().hex[:6]}.csv"
    )

    ser = None
    samples_written = 0
    invalid_lines = 0
    recording_succeeded = False

    try:
        try:
            ser = serial.Serial(
                serial_port,
                baud_rate,
                timeout=1,
            )
        except (SerialException, OSError) as exc:
            raise RecordingError(
                f"Could not connect to the ESP32 on {serial_port}. "
                "Check the USB cable, board power and selected port."
            ) from exc

        # Opening the serial port may reset the ESP32.
        time.sleep(2)
        ser.reset_input_buffer()

        start_time = time.monotonic()
        last_valid_sample_time = start_time

        with filename.open(
            "x",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            file.flush()

            while time.monotonic() - start_time < duration_seconds:

                try:
                    raw_line = ser.readline()
                except (SerialException, OSError) as exc:
                    raise RecordingError(
                        "The ESP32 disconnected during recording. "
                        "Check the connection and retry."
                    ) from exc

                now = time.monotonic()

                if not raw_line:
                    if now - last_valid_sample_time > 5:
                        raise RecordingError(
                            "No valid sensor readings received for "
                            "5 seconds. Check the ESP32, wiring and "
                            "serial output."
                        )
                    continue

                try:
                    line = raw_line.decode("utf-8", errors="strict").strip()
                except UnicodeDecodeError:
                    invalid_lines += 1
                    continue

                parts = line.split(",")

                if len(parts) != 4:
                    invalid_lines += 1
                    continue

                try:
                    values = [float(part) for part in parts]
                except ValueError:
                    invalid_lines += 1
                    continue

                if not all(math.isfinite(value) for value in values):
                    invalid_lines += 1
                    continue

                ax, ay, az, temperature = values

                # Broad corruption checks; preserve normal vibration spikes.
                if (
                    abs(ax) > 2.5
                    or abs(ay) > 2.5
                    or abs(az) > 2.5
                    or temperature < -40
                    or temperature > 125
                ):
                    invalid_lines += 1
                    continue

                timestamp = time.monotonic() - start_time

                writer.writerow([
                    round(timestamp, 6),
                    ax,
                    ay,
                    az,
                    temperature,
                ])

                samples_written += 1
                last_valid_sample_time = now

                if samples_written % 100 == 0:
                    file.flush()

                if progress_callback is not None:
                    elapsed = min(
                        time.monotonic() - start_time,
                        duration_seconds,
                    )
                    progress_callback(elapsed / duration_seconds)

        if samples_written < 100:
            raise RecordingError(
                f"Only {samples_written} valid samples were collected. "
                "At least 100 are required. Check the connection and retry."
            )

        recording_succeeded = True

        return {
            "filename": str(filename),
            "samples": samples_written,
            "invalid_lines": invalid_lines,
            "duration_seconds": duration_seconds,
        }

    except RecordingError:
        raise

    except (OSError, csv.Error) as exc:
        raise RecordingError(
            f"Recording or file saving failed: {exc}"
        ) from exc

    finally:
        if ser is not None:
            try:
                if ser.is_open:
                    ser.close()
            except (SerialException, OSError):
                pass

        # Delete only the file created by this attempt if it failed.
        if not recording_succeeded and filename.exists():
            try:
                filename.unlink()
            except OSError:
                # Leave the file in place if the operating system
                # prevents deletion; never delete older recordings.
                pass
