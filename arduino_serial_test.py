import argparse
import sys
import time

try:
    import serial
except ImportError:
    print("Missing dependency: pyserial")
    print("Install with: pip install pyserial")
    sys.exit(2)


def parse_args():
    parser = argparse.ArgumentParser(description="Arduino USB serial test")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Arduino serial port")
    parser.add_argument("--baud", type=int, default=9600, help="Baud rate")
    parser.add_argument("--message", default="PING", help="Message to send")
    parser.add_argument("--wait", type=float, default=6.0, help="Seconds to wait for a response")
    return parser.parse_args()


def normalize_response(response):
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if len(lines) > 1 and lines[0] == "READY":
        lines = lines[1:]
    return "\n".join(lines)


def main():
    args = parse_args()
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.5)
    except Exception as exc:
        print(f"FAILED: could not open {args.port} at {args.baud} baud")
        print(str(exc))
        sys.exit(2)

    try:
        time.sleep(2.0)
        ser.read_all()
        ser.reset_input_buffer()
        ser.write((args.message + "\n").encode("ascii", errors="ignore"))
        ser.flush()

        deadline = time.time() + args.wait
        parts = []
        while time.time() < deadline:
            try:
                chunk = ser.read(256)
            except serial.SerialException as exc:
                print(f"Serial read interrupted: {exc}")
                break
            if chunk:
                parts.append(chunk)

        response = normalize_response(b"".join(parts).decode(errors="ignore").strip())
        print(f"sent: {args.message!r}")
        print(f"received: {response!r}")
        if not response:
            print("No response from Arduino.")
            print("Either the sketch is not running, the baud rate is different, or the sketch does not answer this message.")
            sys.exit(1)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
