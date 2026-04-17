import argparse
import os
import sys
import time

import serial
from serial.tools import list_ports

DEFAULT_SCAN_PORTS = ["/dev/serial0", "/dev/ttyS0", "/dev/ttyAMA0", "/dev/serial1"]
DEFAULT_SCAN_BAUDS = [9600, 38400, 57600, 115200]


def nmea_to_decimal(raw, direction):
    if not raw or not direction:
        return None
    if direction in ("N", "S"):
        degrees = int(raw[:2])
        minutes = float(raw[2:])
    else:
        degrees = int(raw[:3])
        minutes = float(raw[3:])
    value = degrees + (minutes / 60.0)
    if direction in ("S", "W"):
        value = -value
    return value


def parse_gga(parts):
    if len(parts) < 10:
        return None
    lat = nmea_to_decimal(parts[2], parts[3])
    lon = nmea_to_decimal(parts[4], parts[5])
    fix_quality = parts[6]
    satellites = parts[7]
    altitude = parts[9]
    return {
        "type": "GGA",
        "lat": lat,
        "lon": lon,
        "fix_quality": fix_quality,
        "satellites": satellites,
        "altitude_m": altitude,
    }


def parse_rmc(parts):
    if len(parts) < 10:
        return None
    lat = nmea_to_decimal(parts[3], parts[4])
    lon = nmea_to_decimal(parts[5], parts[6])
    return {
        "type": "RMC",
        "status": parts[2],
        "lat": lat,
        "lon": lon,
        "speed_knots": parts[7],
        "course_deg": parts[8],
        "date": parts[9],
    }


def parse_nmea(line):
    if not line.startswith("$"):
        return None
    parts = line.split(",")
    sentence = parts[0]
    if sentence.endswith("GGA"):
        return parse_gga(parts)
    if sentence.endswith("RMC"):
        return parse_rmc(parts)
    return None


def format_candidate_ports():
    ports = sorted({port.device for port in list_ports.comports()})
    serial_symlinks = [path for path in ("/dev/serial0", "/dev/serial1") if os.path.exists(path)]
    for path in serial_symlinks:
        if path not in ports:
            ports.append(path)
    return ports


def probe_port(port, baud, timeout):
    try:
        ser = serial.Serial(port, baud, timeout=1)
    except PermissionError:
        return {"port": port, "baud": baud, "status": "permission_denied"}
    except serial.SerialException as exc:
        return {"port": port, "baud": baud, "status": "open_failed", "detail": str(exc)}

    with ser:
        deadline = time.time() + timeout
        bytes_seen = 0
        lines = []
        while time.time() < deadline:
            data = ser.readline()
            if not data:
                continue
            bytes_seen += len(data)
            line = data.decode("ascii", errors="replace").strip()
            if line:
                lines.append(line)
            if len(lines) >= 3:
                break

    return {
        "port": port,
        "baud": baud,
        "status": "ok" if bytes_seen else "no_data",
        "bytes_seen": bytes_seen,
        "lines": lines,
    }


def main():
    parser = argparse.ArgumentParser(description="Quick GPS UART/NMEA test")
    parser.add_argument("--port", default="/dev/serial0", help="Serial port path")
    parser.add_argument("--baud", type=int, default=9600, help="GPS baud rate")
    parser.add_argument("--timeout", type=float, default=15.0, help="How long to wait for data")
    parser.add_argument("--raw", action="store_true", help="Print every raw NMEA line")
    parser.add_argument("--list-ports", action="store_true", help="List detected serial ports and exit")
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Probe common serial ports and baud rates for any incoming GPS/NMEA data",
    )
    args = parser.parse_args()

    if args.list_ports:
        ports = format_candidate_ports()
        if not ports:
            print("No serial ports detected.")
            return 1
        print("Detected serial ports:")
        for port in ports:
            print(port)
        return 0

    if args.scan:
        ports = format_candidate_ports()
        for candidate in DEFAULT_SCAN_PORTS:
            if os.path.exists(candidate) and candidate not in ports:
                ports.append(candidate)
        if not ports:
            print("No serial ports detected.", file=sys.stderr)
            return 1

        print(f"Scanning {len(ports)} port(s) across baud rates {DEFAULT_SCAN_BAUDS}...")
        found_data = False
        for port in ports:
            for baud in DEFAULT_SCAN_BAUDS:
                result = probe_port(port, baud, min(args.timeout, 3.0))
                if result["status"] == "permission_denied":
                    print(f"{port} @ {baud}: permission denied")
                    continue
                if result["status"] == "open_failed":
                    print(f"{port} @ {baud}: open failed ({result['detail']})")
                    continue
                if result["status"] == "no_data":
                    print(f"{port} @ {baud}: no data")
                    continue

                found_data = True
                print(f"{port} @ {baud}: received {result['bytes_seen']} byte(s)")
                for line in result["lines"]:
                    print(f"  {line}")

        if found_data:
            return 0

        print("No data found on any scanned port/baud combination.", file=sys.stderr)
        print("Check GPS TX -> Pi RX, common ground, module power, UART enablement, and baud rate.", file=sys.stderr)
        return 1

    try:
        ser = serial.Serial(args.port, args.baud, timeout=1)
    except PermissionError:
        print(
            f"Permission denied opening {args.port}. "
            "Try: sudo python3 test_gps.py --port "
            f"{args.port} --baud {args.baud} --raw",
            file=sys.stderr,
        )
        print("Then add your user to the serial-access group (often 'dialout') for permanent access.", file=sys.stderr)
        ports = format_candidate_ports()
        if ports:
            print("Detected serial ports:", ", ".join(ports), file=sys.stderr)
        return 1
    except serial.SerialException as exc:
        print(f"Could not open {args.port}: {exc}", file=sys.stderr)
        ports = format_candidate_ports()
        if ports:
            print("Detected serial ports:", ", ".join(ports), file=sys.stderr)
        return 1

    with ser:
        print(f"Listening on {args.port} at {args.baud} baud for up to {args.timeout:.0f}s...")
        deadline = time.time() + args.timeout
        saw_data = False
        while time.time() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            saw_data = True
            line = raw.decode("ascii", errors="replace").strip()
            if args.raw:
                print(line)
            parsed = parse_nmea(line)
            if not parsed:
                continue
            if parsed["type"] == "GGA":
                print(
                    "GGA "
                    f"fix={parsed['fix_quality']} sats={parsed['satellites']} "
                    f"lat={parsed['lat']} lon={parsed['lon']} alt_m={parsed['altitude_m']}"
                )
            elif parsed["type"] == "RMC":
                print(
                    "RMC "
                    f"status={parsed['status']} lat={parsed['lat']} lon={parsed['lon']} "
                    f"speed_knots={parsed['speed_knots']} course_deg={parsed['course_deg']}"
                )
                if parsed["status"] == "A":
                    return 0

        if not saw_data:
            print("No serial data received. Check TX/RX wiring, port, baud rate, and power.", file=sys.stderr)
            return 1

        print("Serial data was received, but no active GPS fix was found within the timeout.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
