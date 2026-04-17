import argparse
import sys
import time

import serial

COMMON_BAUD_RATES = (9600, 19200, 38400, 57600, 115200)


def read_until_quiet(ser, quiet_time, max_wait):
    chunks = []
    end_time = time.time() + max_wait
    last_data_time = time.time()

    while time.time() < end_time:
        waiting = ser.in_waiting
        if waiting:
            chunks.append(ser.read(waiting))
            last_data_time = time.time()
            continue

        if chunks and (time.time() - last_data_time) >= quiet_time:
            break

        time.sleep(0.05)

    return b"".join(chunks).decode("ascii", errors="replace")


def send_at(ser, command, quiet_time=0.4, max_wait=3.0):
    ser.reset_input_buffer()
    ser.write((command + "\r").encode("ascii"))
    ser.flush()
    response = read_until_quiet(ser, quiet_time=quiet_time, max_wait=max_wait)
    return response.strip()


def require_ok(command, response):
    if "OK" not in response:
        raise RuntimeError(f"{command} failed.\nResponse:\n{response or '<no response>'}")


def try_basic_at(ser, attempts=3, delay=0.6):
    last_response = ""
    for _ in range(attempts):
        last_response = send_at(ser, "AT")
        if "OK" in last_response:
            return last_response
        time.sleep(delay)
    return last_response


def probe_baud_rates(port, timeout, baud_rates):
    for baud in baud_rates:
        try:
            ser = serial.Serial(port, baud, timeout=timeout)
        except serial.SerialException:
            continue

        with ser:
            response = try_basic_at(ser, attempts=2, delay=0.4)
            if "OK" in response:
                return baud, response
    return None, ""


def main():
    parser = argparse.ArgumentParser(description="Quick SIM800L UART test")
    parser.add_argument("--port", default="/dev/serial0", help="Serial port path")
    parser.add_argument("--baud", type=int, default=9600, help="SIM800L baud rate")
    parser.add_argument("--pin", help="SIM PIN if the SIM reports that it is locked")
    parser.add_argument("--timeout", type=float, default=1.0, help="Serial read timeout in seconds")
    parser.add_argument("--at-attempts", type=int, default=5, help="How many AT sync attempts to make before failing")
    parser.add_argument(
        "--scan-baud",
        action="store_true",
        help="Probe common SIM800L baud rates if the configured baud does not reply",
    )
    parser.add_argument("--sms-to", help="Destination phone number for SMS test")
    parser.add_argument("--sms-text", default="SIM800L test from Raspberry Pi", help="Text for SMS test")
    args = parser.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=args.timeout)
    except serial.SerialException as exc:
        print(f"Could not open {args.port}: {exc}", file=sys.stderr)
        return 1

    with ser:
        print(f"Connected to {args.port} at {args.baud} baud")

        response = try_basic_at(ser, attempts=args.at_attempts)
        print(f"\n> AT\n{response or '<no response>'}")
        if "OK" not in response:
            if args.scan_baud:
                found_baud, found_response = probe_baud_rates(args.port, args.timeout, COMMON_BAUD_RATES)
                if found_baud is not None:
                    print(
                        f"\nNo reply at {args.baud}, but the modem responded at {found_baud} baud.\n"
                        f"Retry with: python3 test_sim800l.py --port {args.port} --baud {found_baud}"
                    )
                    print(f"\n> AT [{found_baud}]\n{found_response or '<no response>'}")
                    return 1

            print(
                "No response to AT.\n"
                "Check RX/TX crossover, GND, SIM800L power supply, the UART device path, and whether Linux serial login is disabled.\n"
                "You can also retry with --scan-baud to probe common baud rates.",
                file=sys.stderr,
            )
            return 1

        for command in ("ATE0", "ATI"):
            response = send_at(ser, command)
            print(f"\n> {command}\n{response or '<no response>'}")

        response = send_at(ser, "AT+CPIN?")
        print(f"\n> AT+CPIN?\n{response or '<no response>'}")
        if "SIM PIN" in response:
            if not args.pin:
                print("SIM is PIN-locked. Re-run with --pin <pin>.", file=sys.stderr)
                return 1
            response = send_at(ser, f'AT+CPIN="{args.pin}"', max_wait=8.0)
            print(f'\n> AT+CPIN="{args.pin}"\n{response or "<no response>"}')
            require_ok("AT+CPIN", response)
            time.sleep(3)

        response = send_at(ser, "AT+CSQ")
        print(f"\n> AT+CSQ\n{response or '<no response>'}")

        response = send_at(ser, "AT+CREG?")
        print(f"\n> AT+CREG?\n{response or '<no response>'}")
        registered = any(token in response for token in (",1", ",5"))
        if not registered:
            print("Modem replied, but it is not registered on the mobile network yet.", file=sys.stderr)

        response = send_at(ser, "AT+COPS?")
        print(f"\n> AT+COPS?\n{response or '<no response>'}")

        if args.sms_to:
            response = send_at(ser, "AT+CMGF=1")
            print(f"\n> AT+CMGF=1\n{response or '<no response>'}")
            require_ok("AT+CMGF=1", response)

            ser.reset_input_buffer()
            ser.write(f'AT+CMGS="{args.sms_to}"\r'.encode("ascii"))
            ser.flush()
            prompt = read_until_quiet(ser, quiet_time=0.3, max_wait=5.0)
            print(f'\n> AT+CMGS="{args.sms_to}"\n{prompt or "<no response>"}')
            if ">" not in prompt:
                print("Modem did not enter SMS input mode.", file=sys.stderr)
                return 1

            ser.write(args.sms_text.encode("ascii", errors="replace") + b"\x1a")
            ser.flush()
            response = read_until_quiet(ser, quiet_time=1.0, max_wait=20.0)
            print(f"\n> SMS body\n{response or '<no response>'}")
            require_ok("AT+CMGS", response)

        return 0


if __name__ == "__main__":
    raise SystemExit(main())
