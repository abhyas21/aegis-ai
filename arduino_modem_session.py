import argparse
import sys
import time

try:
    import serial
except ImportError:
    print("Missing dependency: pyserial", file=sys.stderr)
    print("Install with: pip install pyserial", file=sys.stderr)
    raise SystemExit(2)


def parse_args():
    parser = argparse.ArgumentParser(description="Run multiple modem bridge commands over one Arduino USB session")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Arduino serial port")
    parser.add_argument("--baud", type=int, default=9600, help="Arduino baud rate")
    parser.add_argument("--startup-delay", type=float, default=2.0, help="Seconds to wait after opening the port")
    parser.add_argument("--wait", type=float, default=6.0, help="Max seconds to wait for each response")
    parser.add_argument("--quiet", type=float, default=0.5, help="Stop reading after this many quiet seconds")
    parser.add_argument("commands", nargs="+", help="Commands to send, for example MODEM|AT+CREG?")
    return parser.parse_args()


def read_response(ser, wait_s, quiet_s):
    deadline = time.time() + wait_s
    last_data = None
    parts = []
    while time.time() < deadline:
        chunk = ser.read(256)
        if chunk:
            parts.append(chunk)
            last_data = time.time()
            continue
        if last_data is not None and (time.time() - last_data) >= quiet_s:
            break
    text = b"".join(parts).decode(errors="ignore").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and lines[0] == "READY":
        lines = lines[1:]
    return "\n".join(lines)


def main():
    args = parse_args()
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
    except Exception as exc:
        print(f"FAILED: could not open {args.port} at {args.baud} baud", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    try:
        time.sleep(args.startup_delay)
        ser.reset_input_buffer()

        for command in args.commands:
            ser.reset_input_buffer()
            ser.write((command + "\n").encode("ascii", errors="ignore"))
            ser.flush()
            response = read_response(ser, args.wait, args.quiet)
            print(f">>> {command}")
            print(response or "<no response>")
    finally:
        ser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
