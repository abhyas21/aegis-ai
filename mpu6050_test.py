import sys
import time

try:
    from smbus2 import SMBus
except ImportError:
    print("Missing dependency: smbus2")
    print("Install with: pip install smbus2")
    sys.exit(2)


ADDRESS_CANDIDATES = (0x68, 0x69)
WHO_AM_I = 0x75
PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H = 0x43


def read_word(bus, addr, reg):
    high = bus.read_byte_data(addr, reg)
    low = bus.read_byte_data(addr, reg + 1)
    value = (high << 8) | low
    if value >= 0x8000:
        value -= 0x10000
    return value


def find_sensor(bus):
    for addr in ADDRESS_CANDIDATES:
        try:
            who = bus.read_byte_data(addr, WHO_AM_I)
        except OSError:
            continue
        if who in (0x68, 0x69):
            return addr, who
    return None, None


def main():
    bus = SMBus(1)
    try:
        addr, who = find_sensor(bus)
        if addr is None:
            print("MPU6050 not detected on I2C bus 1")
            print("Expected address: 0x68 or 0x69")
            sys.exit(1)

        bus.write_byte_data(addr, PWR_MGMT_1, 0)
        time.sleep(0.1)

        ax = read_word(bus, addr, ACCEL_XOUT_H)
        ay = read_word(bus, addr, ACCEL_XOUT_H + 2)
        az = read_word(bus, addr, ACCEL_XOUT_H + 4)
        gx = read_word(bus, addr, GYRO_XOUT_H)
        gy = read_word(bus, addr, GYRO_XOUT_H + 2)
        gz = read_word(bus, addr, GYRO_XOUT_H + 4)

        print(f"MPU6050 detected at 0x{addr:02X}, WHO_AM_I=0x{who:02X}")
        print(f"accel_raw: x={ax} y={ay} z={az}")
        print(f"gyro_raw: x={gx} y={gy} z={gz}")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
