"""Tests for hand detection. Run with:  python -m pytest tests -v"""

import numpy as np
import pytest

from src.detection.hand_detection import HandDetector


def test_blank_frame_has_no_hands():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with HandDetector(static_image_mode=True) as detector:
        assert detector.detect(blank) == []


def test_empty_frame_raises_error():
    with HandDetector() as detector:
        with pytest.raises(ValueError):
            detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))


def test_draw_without_detection_returns_frame_unchanged():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with HandDetector() as detector:
        assert detector.draw(frame) is frame
