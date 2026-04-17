import argparse
import glob
import math
import os
import re
import sys
import time

try:
    import serial
except ImportError:
    print("Missing dependency: pyserial", file=sys.stderr)
    print("Install with: pip install pyserial", file=sys.stderr)
    raise SystemExit(2)

try:
    from smbus2 import SMBus
except ImportError:
    try:
        from smbus import SMBus  # type: ignore
    except ImportError:
        print("Missing dependency: smbus2", file=sys.stderr)
        print("Install with: pip install smbus2", file=sys.stderr)
        raise SystemExit(2)


ACCEL_SCALE = 16384.0
GYRO_SCALE = 131.0
WHO_AM_I = 0x75
PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H = 0x43
MPU_CANDIDATES = (0x68, 0x69)


class Mpu6050:
    def __init__(self, bus_number=1, address=None):
        self.bus = SMBus(bus_number)
        self.address = self._detect_address(address)
        self.bus.write_byte_data(self.address, PWR_MGMT_1, 0)
        time.sleep(0.1)

    def _detect_address(self, address):
        candidates = (address,) if address is not None else MPU_CANDIDATES
        for candidate in candidates:
            try:
                who = self.bus.read_byte_data(candidate, WHO_AM_I)
            except OSError:
                continue
            if who in (0x68, 0x69, 0x70, 0x71, 0x73):
                return candidate
        raise RuntimeError("MPU6050 not detected on I2C bus 1 at 0x68 or 0x69")

    def close(self):
        self.bus.close()

    def _read_word(self, register):
        high = self.bus.read_byte_data(self.address, register)
        low = self.bus.read_byte_data(self.address, register + 1)
        value = (high << 8) | low
        if value >= 0x8000:
            value -= 0x10000
        return value

    def read_sample(self):
        ax_raw = self._read_word(ACCEL_XOUT_H)
        ay_raw = self._read_word(ACCEL_XOUT_H + 2)
        az_raw = self._read_word(ACCEL_XOUT_H + 4)
        gx_raw = self._read_word(GYRO_XOUT_H)
        gy_raw = self._read_word(GYRO_XOUT_H + 2)
        gz_raw = self._read_word(GYRO_XOUT_H + 4)

        ax_g = ax_raw / ACCEL_SCALE
        ay_g = ay_raw / ACCEL_SCALE
        az_g = az_raw / ACCEL_SCALE
        gx_dps = gx_raw / GYRO_SCALE
        gy_dps = gy_raw / GYRO_SCALE
        gz_dps = gz_raw / GYRO_SCALE

        accel_g = math.sqrt(ax_g * ax_g + ay_g * ay_g + az_g * az_g)
        gyro_dps = math.sqrt(gx_dps * gx_dps + gy_dps * gy_dps + gz_dps * gz_dps)
        pitch_deg = math.degrees(math.atan2(ax_g, math.sqrt(ay_g * ay_g + az_g * az_g)))
        roll_deg = math.degrees(math.atan2(ay_g, math.sqrt(ax_g * ax_g + az_g * az_g)))

        return {
            "accel_g": accel_g,
            "gyro_dps": gyro_dps,
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "ax_g": ax_g,
            "ay_g": ay_g,
            "az_g": az_g,
        }


class ArduinoBridge:
    def __init__(self, port="/dev/ttyACM0", baud=9600, timeout=0.4, startup_delay=2.0):
        self.port = self._resolve_port(port)
        self.serial = serial.Serial(self.port, baud, timeout=timeout)
        time.sleep(startup_delay)
        self.serial.reset_input_buffer()

    def close(self):
        self.serial.close()

    def _resolve_port(self, port):
        if port and port.lower() != "auto" and os.path.exists(port):
            return port

        candidates = []
        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            candidates.extend(sorted(glob.glob(pattern)))

        if candidates:
            return candidates[0]

        return port

    @staticmethod
    def _normalize_response(text):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > 1 and lines[0] == "READY":
            lines = lines[1:]
        return "\n".join(lines)

    def send_command(self, command, wait_s=3.0, quiet_s=0.4, retries=1):
        attempts = max(1, retries)
        for attempt in range(attempts):
            self.serial.reset_input_buffer()
            self.serial.write((command + "\n").encode("ascii", errors="ignore"))
            self.serial.flush()

            chunks = []
            deadline = time.time() + wait_s
            last_data = None

            while time.time() < deadline:
                chunk = self.serial.read(256)
                if chunk:
                    chunks.append(chunk)
                    last_data = time.time()
                    continue
                if last_data is not None and (time.time() - last_data) >= quiet_s:
                    break

            response = self._normalize_response(
                b"".join(chunks).decode("ascii", errors="replace").strip()
            )
            if response or attempt == (attempts - 1):
                return response
            time.sleep(0.25)

        return ""


class FallDetector:
    def __init__(self, freefall_g=0.6, impact_g=2.6, gyro_dps=240.0, orientation_delta_deg=35.0, window_s=1.2, cooldown_s=15.0):
        self.freefall_g = freefall_g
        self.impact_g = impact_g
        self.gyro_dps = gyro_dps
        self.orientation_delta_deg = orientation_delta_deg
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.last_freefall_at = None
        self.last_alert_at = 0.0
        self.prev_pitch = None
        self.prev_roll = None

    def update(self, sample, now):
        accel_g = sample["accel_g"]
        gyro_dps = sample["gyro_dps"]
        pitch_deg = sample["pitch_deg"]
        roll_deg = sample["roll_deg"]

        orientation_delta = 0.0
        if self.prev_pitch is not None and self.prev_roll is not None:
            orientation_delta = max(abs(pitch_deg - self.prev_pitch), abs(roll_deg - self.prev_roll))
        self.prev_pitch = pitch_deg
        self.prev_roll = roll_deg

        if accel_g <= self.freefall_g:
            self.last_freefall_at = now

        if self.last_freefall_at is not None and (now - self.last_freefall_at) > self.window_s:
            self.last_freefall_at = None

        if self.last_freefall_at is None:
            return None

        if accel_g >= self.impact_g and gyro_dps >= self.gyro_dps and orientation_delta >= self.orientation_delta_deg:
            if (now - self.last_alert_at) >= self.cooldown_s:
                self.last_alert_at = now
                self.last_freefall_at = None
                return (
                    f"freefall->{accel_g:.2f}g impact, gyro={gyro_dps:.0f}dps, "
                    f"orientation_change={orientation_delta:.0f}deg"
                )

        return None


def build_alert_command(phone, message):
    safe_message = message.replace("|", "/").replace("\n", " ").strip()
    phone = (phone or "").strip()
    return f"ALERT|{phone}|{safe_message}"


def parse_args():
    parser = argparse.ArgumentParser(description="Raspberry Pi emergency monitor for MPU6050 + Arduino bridge")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Arduino USB serial port")
    parser.add_argument("--baud", type=int, default=9600, help="Arduino USB baud rate")
    parser.add_argument("--bus", type=int, default=1, help="MPU6050 I2C bus")
    parser.add_argument("--addr", type=lambda value: int(value, 0), help="MPU6050 I2C address (default: auto)")
    parser.add_argument("--phone", help="Override alert phone number instead of the Arduino default")
    parser.add_argument("--message", default="Emergency alert from Raspberry Pi", help="Alert text sent with SMS")
    parser.add_argument("--status", action="store_true", help="Query Arduino status and exit")
    parser.add_argument("--simulate-alert", action="store_true", help="Send an alert command immediately and exit")
    parser.add_argument("--interval", type=float, default=0.05, help="Sensor polling interval in seconds")
    parser.add_argument("--freefall-g", type=float, default=0.6, help="Freefall acceleration threshold in g")
    parser.add_argument("--impact-g", type=float, default=2.6, help="Impact acceleration threshold in g")
    parser.add_argument("--gyro-dps", type=float, default=240.0, help="Gyroscope threshold in degrees per second")
    parser.add_argument("--orientation-deg", type=float, default=35.0, help="Orientation change threshold in degrees")
    parser.add_argument("--window-s", type=float, default=1.2, help="Allowed time between freefall and impact")
    parser.add_argument("--cooldown-s", type=float, default=15.0, help="Minimum time between alerts")
    return parser.parse_args()


def parse_status_fields(status_text):
    if not status_text:
        return {}
    return {key: value for key, value in re.findall(r"([A-Z]+)=([^\s]+)", status_text)}


def print_bridge_status(bridge):
    pong = bridge.send_command("PING", wait_s=3.0, quiet_s=0.5, retries=2)
    status = bridge.send_command("STATUS", wait_s=8.0, quiet_s=0.8, retries=2)
    print(f"PING: {pong or '<no response>'}")
    print(f"STATUS: {status or '<no response>'}")
    fields = parse_status_fields(status)
    warnings = []
    if fields.get("GPS") == "NOFIX":
        warnings.append("GPS has no satellite fix yet")
    if fields.get("GSM") == "NORESP":
        warnings.append("SIM800L is not responding")
    elif fields.get("REG") == "NO":
        warnings.append("SIM800L is responding but not registered on the network")
    if fields.get("PIN") == "LOCKED":
        warnings.append("SIM card is PIN-locked")
    for warning in warnings:
        print(f"WARNING: {warning}")


def main():
    args = parse_args()

    try:
        bridge = ArduinoBridge(port=args.port, baud=args.baud)
    except serial.SerialException as exc:
        print(f"Could not open Arduino bridge on {args.port}: {exc}", file=sys.stderr)
        return 1

    try:
        if args.status:
            print_bridge_status(bridge)
            return 0

        if args.simulate_alert:
            print_bridge_status(bridge)
            command = build_alert_command(args.phone, args.message)
            response = bridge.send_command(command, wait_s=25.0, quiet_s=1.0)
            print(f"ALERT: {response or '<no response>'}")
            return 0 if "ALERT OK" in response else 1

        sensor = Mpu6050(bus_number=args.bus, address=args.addr)
        detector = FallDetector(
            freefall_g=args.freefall_g,
            impact_g=args.impact_g,
            gyro_dps=args.gyro_dps,
            orientation_delta_deg=args.orientation_deg,
            window_s=args.window_s,
            cooldown_s=args.cooldown_s,
        )

        print_bridge_status(bridge)
        print(f"Arduino bridge port: {bridge.port}")
        print(f"MPU6050 connected at address 0x{sensor.address:02X}")
        print("Monitoring for fall events. Press Ctrl+C to stop.")

        last_print_at = 0.0
        try:
            while True:
                now = time.time()
                sample = sensor.read_sample()
                reason = detector.update(sample, now)

                if (now - last_print_at) >= 1.0:
                    print(
                        f"accel={sample['accel_g']:.2f}g "
                        f"gyro={sample['gyro_dps']:.0f}dps "
                        f"pitch={sample['pitch_deg']:.1f} "
                        f"roll={sample['roll_deg']:.1f}"
                    )
                    last_print_at = now

                if reason:
                    command = build_alert_command(args.phone, f"{args.message} ({reason})")
                    response = bridge.send_command(command, wait_s=25.0, quiet_s=1.0)
                    print(f"FALL DETECTED: {reason}")
                    print(f"ARDUINO: {response or '<no response>'}")

                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("Stopped.")
            return 0
        finally:
            sensor.close()
    finally:
        bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
