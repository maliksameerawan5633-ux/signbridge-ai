"""SignBridge AI - Milestone 2: live webcam hand detection.

Run:   python main.py
Keys:  q or ESC = quit
       --camera N  to use a different camera index (default 0)
"""

import argparse
import sys
import time

import cv2

from src.detection.hand_detection import HandDetector


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam or raise a clear error."""
    # CAP_DSHOW is faster and more reliable on Windows; ignored elsewhere.
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera {index}. Close other apps using the camera, "
            "check Windows camera privacy settings, or try --camera 1."
        )
    return cap


def run(camera_index: int) -> None:
    cap = open_camera(camera_index)
    previous_time = time.time()
    window = "SignBridge AI - Hand Detection (press q to quit)"

    with HandDetector(max_hands=2) as detector:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera returned no frame. Stopping.")
                    break

                frame = cv2.flip(frame, 1)  # mirror view feels natural
                hands = detector.detect(frame)
                detector.draw(frame)

                # Status text
                if hands:
                    names = ", ".join(f"{h.label} ({h.confidence:.0%})" for h in hands)
                    status, colour = f"Hands detected: {names}", (0, 200, 0)
                else:
                    status, colour = "No hand detected", (0, 0, 255)
                cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, colour, 2)

                now = time.time()
                fps = 1.0 / max(now - previous_time, 1e-6)
                previous_time = now
                cv2.putText(frame, f"FPS: {fps:.0f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI webcam hand detection")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    args = parser.parse_args()
    try:
        run(args.camera)
    except RuntimeError as error:
        print(f"Error: {error}")
        sys.exit(1)
