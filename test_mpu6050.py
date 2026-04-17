import argparse
import sys
import time

try:
    from smbus2 import SMBus
except ImportError:
    from smbus import SMBus


MPU6050_ADDR = 0x68
WHO_AM_I = 0x75
PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H = 0x43
KNOWN_WHO_AM_I = {
    0x68: "MPU-6050/MPU-6000",
    0x69: "MPU-6050/MPU-6000 (AD0 high)",
    0x70: "MPU-6500",
    0x71: "MPU-9250/MPU-9255",
    0x73: "MPU-9250 variant",
}


def read_word_2c(bus, addr, reg):
    high = bus.read_byte_data(addr, reg)
    low = bus.read_byte_data(addr, reg + 1)
    value = (high << 8) | low
    if value >= 0x8000:
        value = -((65535 - value) + 1)
    return value


def main():
    parser = argparse.ArgumentParser(description="Quick MPU-6050 I2C test")
    parser.add_argument("--bus", type=int, default=1, help="I2C bus number, usually 1 on Raspberry Pi")
    parser.add_argument("--addr", type=lambda x: int(x, 0), default=MPU6050_ADDR, help="I2C address, default 0x68")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to print")
    parser.add_argument("--delay", type=float, default=0.2, help="Delay between samples in seconds")
    parser.add_argument(
        "--skip-id-check",
        action="store_true",
        help="Continue even if WHO_AM_I is not a known MPU-60x0/92x0 value",
    )
    args = parser.parse_args()

    try:
        bus = SMBus(args.bus)
    except FileNotFoundError:
        print(f"I2C bus /dev/i2c-{args.bus} not found. Enable I2C on the Pi first.", file=sys.stderr)
        return 1

    with bus:
        try:
            who_am_i = bus.read_byte_data(args.addr, WHO_AM_I)
        except OSError as exc:
            print(
                f"Could not reach device at address 0x{args.addr:02X} on /dev/i2c-{args.bus}: {exc}",
                file=sys.stderr,
            )
            return 1

        if who_am_i not in KNOWN_WHO_AM_I:
            print(
                f"Unexpected WHO_AM_I value: 0x{who_am_i:02X}. "
                "This is not a standard MPU-6050/6500/9250 ID.",
                file=sys.stderr,
            )
            print(
                "Check wiring, bus/address selection, or run again with --skip-id-check if this is a clone board.",
                file=sys.stderr,
            )
            if not args.skip_id_check:
                return 1
        else:
            print(f"Detected device ID 0x{who_am_i:02X}: {KNOWN_WHO_AM_I[who_am_i]}")

        bus.write_byte_data(args.addr, PWR_MGMT_1, 0)
        print(f"MPU-6050 detected at 0x{args.addr:02X} on I2C bus {args.bus}")
        print("Reading accelerometer and gyroscope values...")

        for index in range(args.samples):
            ax = read_word_2c(bus, args.addr, ACCEL_XOUT_H)
            ay = read_word_2c(bus, args.addr, ACCEL_XOUT_H + 2)
            az = read_word_2c(bus, args.addr, ACCEL_XOUT_H + 4)
            gx = read_word_2c(bus, args.addr, GYRO_XOUT_H)
            gy = read_word_2c(bus, args.addr, GYRO_XOUT_H + 2)
            gz = read_word_2c(bus, args.addr, GYRO_XOUT_H + 4)
            print(
                f"{index + 1:02d}: "
                f"accel=({ax:6d}, {ay:6d}, {az:6d}) "
                f"gyro=({gx:6d}, {gy:6d}, {gz:6d})"
            )
            time.sleep(args.delay)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
