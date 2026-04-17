import argparse
import sys
import time

import serial


def parse_args():
    parser = argparse.ArgumentParser(description="SIM800L serial diagnostic")
    parser.add_argument("--port", default="/dev/serial0", help="Serial port")
    parser.add_argument("--baud", type=int, default=9600, help="Baud rate")
    parser.add_argument("--timeout", type=float, default=2.0, help="Read timeout in seconds")
    parser.add_argument("--settle", type=float, default=1.5, help="Seconds to wait after opening the port")
    parser.add_argument("--scan", action="store_true", help="Try common SIM800L baud rates automatically")
    return parser.parse_args()


def safe_reset_input_buffer(ser):
    try:
        ser.reset_input_buffer()
        return None
    except Exception as exc:
        return exc


def send_at(ser, command, pause=1.0):
    reset_error = safe_reset_input_buffer(ser)
    if reset_error is not None:
        return f"<serial buffer reset error: {reset_error}>"

    ser.write((command + "\r\n").encode("ascii"))
    ser.flush()
    time.sleep(pause)

    chunks = []
    deadline = time.time() + max(0.5, ser.timeout or 1.0)
    while time.time() < deadline:
        try:
            chunk = ser.read(256)
        except OSError as exc:
            return f"<serial read error: {exc}>"
        if chunk:
            chunks.append(chunk)
            deadline = time.time() + 0.3
        else:
            break

    return b"".join(chunks).decode(errors="ignore").strip()


def run_probe(args, baud):
    commands = ["AT", "ATI", "AT+CPIN?", "AT+CSQ", "AT+CREG?", "AT+COPS?"]

    try:
        ser = serial.Serial(args.port, baud, timeout=args.timeout)
    except Exception as exc:
        print(f"FAILED: could not open {args.port} at {baud} baud")
        print(str(exc))
        return False, 2

    print(f"Opened {args.port} at {baud} baud")
    time.sleep(args.settle)

    any_response = False
    clean_modem_response = False
    try:
        for command in commands:
            response = send_at(ser, command)
            if response:
                any_response = True
            if "OK" in response or "+CPIN" in response or "+CSQ" in response or "+CREG" in response or "+COPS" in response:
                clean_modem_response = True
            print(f">>> {command}")
            print(response if response else "<no response>")
    finally:
        ser.close()

    if clean_modem_response:
        print("RESULT: modem responded cleanly")
        return True, 0

    if not any_response:
        print("RESULT: no modem response")
        print("Check UART wiring, baud rate, SIM800L power supply, and Raspberry Pi serial-port configuration.")
        return False, 1

    print("RESULT: serial activity detected, but not valid modem replies")
    print("This usually means wrong baud rate, unstable power, wrong TX/RX wiring, or serial-console interference.")
    return False, 1


def main():
    args = parse_args()
    baud_rates = [args.baud]
    if args.scan:
        baud_rates = [9600, 19200, 38400, 57600, 115200]

    for index, baud in enumerate(baud_rates):
        if index:
            print("")
        ok, code = run_probe(args, baud)
        if ok:
            sys.exit(0)

    sys.exit(code)


if __name__ == "__main__":
    main()
