# Emergency Alert System

This project now has both sides of the flow:

- Raspberry Pi monitors the `MPU6050` on I2C.
- Raspberry Pi sends an `ALERT` command to the Arduino over USB serial.
- Arduino reads GPS from the `NEO-6M`, talks to the `SIM800L`, and sends the SMS.

## Wiring

Raspberry Pi 4 to MPU6050:

- `Pin 1` -> `VCC`
- `Pin 3` -> `SDA`
- `Pin 5` -> `SCL`
- `Pin 9` -> `GND`

Arduino Uno to GPS:

- `D4` <- `GPS TX`
- `D3` -> `GPS RX` (optional for most setups)
- `5V` -> `GPS VCC`
- `GND` -> `GPS GND`

Arduino Uno to SIM800L:

- `D7` <- `SIM800L TXD`
- `D8` -> `SIM800L RXD`
- `GND` -> `SIM800L GND`
- `SIM800L VCC` -> separate `3.7V` to `4.2V` supply

Important:

- Put a voltage divider or level shifter on `Arduino D8 -> SIM800L RXD`.
- Keep all grounds common: Pi, Arduino, GPS, and SIM800L power source.

## Files

- [emergency_monitor.py](/home/abhyas/yolo/emergency_monitor.py): Pi-side monitor and alert sender
- [arduino_emergency_bridge.ino](/home/abhyas/yolo/arduino_emergency_bridge.ino): Arduino Uno firmware
- [test_mpu6050.py](/home/abhyas/yolo/test_mpu6050.py): direct MPU6050 test on the Pi
- [arduino_serial_test.py](/home/abhyas/yolo/arduino_serial_test.py): USB serial test to the Uno

## Upload The Arduino Sketch

Upload [arduino_emergency_bridge.ino](/home/abhyas/yolo/arduino_emergency_bridge.ino) to the Arduino Uno.

Before uploading, change this line in the sketch:

```cpp
static const char DEFAULT_ALERT_NUMBER[] = "+0000000000";
```

Replace it with your actual alert phone number.

## Test Order

1. Test the MPU6050 on the Pi:

```bash
python3 /home/abhyas/yolo/test_mpu6050.py
```

2. Test the Arduino USB bridge:

```bash
python3 /home/abhyas/yolo/arduino_serial_test.py
python3 /home/abhyas/yolo/arduino_serial_test.py --message STATUS
```

Expected replies after uploading the sketch:

- `PING` -> `READY` or `PONG`
- `STATUS` -> `STATUS GPS=... GSM=...`

3. Query the full bridge from the Pi:

```bash
python3 /home/abhyas/yolo/emergency_monitor.py --status
```

4. Send a manual SMS test:

```bash
python3 /home/abhyas/yolo/emergency_monitor.py --simulate-alert --message "Manual emergency test"
```

5. Run the live monitor:

```bash
python3 /home/abhyas/yolo/emergency_monitor.py
```

## Current Hardware Reality

If these tests still fail:

- no MPU6050 found -> wiring or power problem on Pi I2C
- no `PONG`/`STATUS` from Arduino -> sketch not uploaded or wrong USB port
- `GSM=NORESP` -> SIM800L wiring, power, baud, or SIM/network problem
- `GPS=NOFIX` -> GPS is powered but does not yet have a satellite fix
