"""Hand detection using MediaPipe Hands.

This module wraps MediaPipe so the rest of the project never has to touch
MediaPipe directly. Give it a BGR frame from OpenCV and it returns the
hands it found, each with 21 landmarks.
"""

from dataclasses import dataclass, field
from typing import List

import cv2
import mediapipe as mp
import numpy as np

NUM_LANDMARKS = 21  # MediaPipe always returns 21 points per hand


@dataclass
class HandData:
    """Information about one detected hand."""

    label: str                # "Left" or "Right" (as seen in a mirrored selfie view)
    confidence: float         # how sure MediaPipe is about left/right (0 to 1)
    landmarks: np.ndarray = field(repr=False)  # shape (21, 3): x, y, z

    # x and y are normalized to the image size (0.0 to 1.0).
    # z is the depth relative to the wrist; smaller means closer to the camera.


class HandDetector:
    """Detects up to `max_hands` hands in a frame and can draw them."""

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
    ) -> None:
        # static_image_mode=False is for video (faster, tracks between frames).
        # static_image_mode=True is for single photos.
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._last_raw_result = None

    def detect(self, frame_bgr: np.ndarray) -> List[HandData]:
        """Find hands in a BGR frame. Returns an empty list if none found."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("detect() received an empty frame.")

        # MediaPipe expects RGB, OpenCV gives BGR.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False  # small speed-up
        result = self._hands.process(frame_rgb)
        self._last_raw_result = result

        hands: List[HandData] = []
        if not result.multi_hand_landmarks:
            return hands

        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks, result.multi_handedness
        ):
            points = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )
            best = handedness.classification[0]
            hands.append(
                HandData(label=best.label, confidence=float(best.score), landmarks=points)
            )
        return hands

    def draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw landmarks and connections from the most recent detect() call."""
        result = self._last_raw_result
        if result is None or not result.multi_hand_landmarks:
            return frame_bgr
        for hand_landmarks in result.multi_hand_landmarks:
            self._mp_draw.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )
        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
