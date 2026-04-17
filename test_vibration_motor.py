import argparse
import sys
import time

from gpiozero import OutputDevice
from gpiozero.exc import BadPinFactory, GPIODeviceError


DEFAULT_GPIO_PIN = 17


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quick vibration motor test using a Raspberry Pi GPIO pin and transistor driver"
    )
    parser.add_argument(
        "--pin",
        type=int,
        default=DEFAULT_GPIO_PIN,
        help="BCM GPIO pin connected to the transistor base resistor (default: 17, physical pin 11)",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=5,
        help="How many on/off pulses to run",
    )
    parser.add_argument(
        "--on-time",
        type=float,
        default=0.4,
        help="Motor ON time per cycle in seconds",
    )
    parser.add_argument(
        "--off-time",
        type=float,
        default=0.4,
        help="Motor OFF time between cycles in seconds",
    )
    parser.add_argument(
        "--hold-on",
        type=float,
        default=0.0,
        help="Keep the motor ON for this many seconds after the pulse test",
    )
    parser.add_argument(
        "--active-low",
        action="store_true",
        help="Invert the output if you are using an inverting driver stage",
    )
    return parser.parse_args()


def print_wiring_summary(pin):
    print("Expected wiring for a BD139 low-side motor switch:")
    print("- Motor red wire -> Pi physical pin 4 (5V)")
    print("- Motor blue wire -> BD139 collector")
    print("- BD139 emitter -> Pi physical pin 14 (GND)")
    print(f"- Pi physical pin 11 (BCM GPIO{pin}) -> 1k resistor -> BD139 base")
    print("- Add a flyback diode across the motor: stripe to 5V, other end to collector")
    print("- If you use a separate 5V motor supply, join its GND to Pi physical pin 14")
    print("")


def main():
    args = parse_args()

    if args.cycles < 0:
        print("--cycles must be 0 or greater", file=sys.stderr)
        return 2
    if args.on_time < 0 or args.off_time < 0 or args.hold_on < 0:
        print("Timing values must be 0 or greater", file=sys.stderr)
        return 2

    print_wiring_summary(args.pin)

    try:
        motor = OutputDevice(args.pin, active_high=not args.active_low, initial_value=False)
    except (BadPinFactory, GPIODeviceError) as exc:
        print(f"Could not access GPIO{args.pin}: {exc}", file=sys.stderr)
        print("Run this on the Raspberry Pi with GPIO access enabled.", file=sys.stderr)
        return 1

    try:
        if args.cycles == 0 and args.hold_on == 0:
            print("Nothing to do: both --cycles and --hold-on are zero.")
            return 0

        for cycle in range(args.cycles):
            print(f"Cycle {cycle + 1}/{args.cycles}: motor ON")
            motor.on()
            time.sleep(args.on_time)

            print(f"Cycle {cycle + 1}/{args.cycles}: motor OFF")
            motor.off()
            if cycle != args.cycles - 1 or args.hold_on > 0:
                time.sleep(args.off_time)

        if args.hold_on > 0:
            print(f"Holding motor ON for {args.hold_on:.2f}s")
            motor.on()
            time.sleep(args.hold_on)
            motor.off()

        print("Vibration motor test complete.")
        return 0
    finally:
        motor.off()
        motor.close()


if __name__ == "__main__":
    raise SystemExit(main())
