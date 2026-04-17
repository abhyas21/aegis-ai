import argparse

import cv2
from picamera2 import Picamera2


def main():
    parser = argparse.ArgumentParser(description="Simple Raspberry Pi camera preview")
    parser.add_argument("--width", type=int, default=640, help="Preview width")
    parser.add_argument("--height", type=int, default=480, help="Preview height")
    args = parser.parse_args()

    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()

    try:
        while True:
            frame = picam2.capture_array()
            cv2.imshow("Camera Preview (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
