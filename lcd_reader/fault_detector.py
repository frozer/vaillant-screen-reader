"""Detect a heater fault code ("F.xx") on the LCD.

On a fault the display shows "F." left of the two digits that normally hold the
temperature, so without this check the code would be read as a temperature. The check
matches a small template of the "F." and ignores the code digits. Tested on F.75 only.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Gray = the "F." cut from an LCD crop resized to LCD_SIZE. Alpha = the pixels to compare:
# the strokes and a narrow margin, so LCD borders, dirt and shading around them don't count.
TEMPLATE_PATH = Path(__file__).with_name('fault_f_template.png')
LCD_SIZE = (330, 189)  # (w, h)
SEARCH_ROWS = slice(0, 112)
SEARCH_COLS = slice(62, 172)
SCALES = (0.92, 1.0, 1.08)     # the LCD box fits a little differently per camera position
BLUR = 2.0
# All 2026 snapshots: 63 F.75 frames score >= 0.70, everything else <= 0.61 (<= 0.58 when
# the crop is really the LCD).
FAULT_THRESHOLD = 0.65
MIN_STD = 1.0                  # flatter than this: nothing drawn, correlation is noise


@lru_cache(maxsize=None)
def _templates():
    """(template, mask) pairs, one per scale."""
    image = cv2.imread(str(TEMPLATE_PATH), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise FileNotFoundError(f'Fault template missing or invalid: {TEMPLATE_PATH}')
    gray = cv2.GaussianBlur(image[:, :, 0].astype(np.float32), (0, 0), BLUR)
    mask = (image[:, :, 3] > 0).astype(np.float32)
    return [(cv2.resize(gray, None, fx=s, fy=s),
             cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST))
            for s in SCALES]


def detect_fault(roi: Optional[np.ndarray]) -> Tuple[bool, float]:
    """Return (is_fault, score) for an LCD crop; (False, 0.0) when there is none."""
    templates = _templates()
    if roi is None or roi.size == 0:
        return False, 0.0
    if roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lcd = cv2.GaussianBlur(cv2.resize(roi, LCD_SIZE).astype(np.float32), (0, 0), BLUR)
    area = lcd[SEARCH_ROWS, SEARCH_COLS]
    if area.std() < MIN_STD:
        return False, 0.0
    score = 0.0
    for template, mask in templates:
        match = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        match = match[np.isfinite(match) & (np.abs(match) < 1.01)]  # flat spots: inf/nan
        if match.size:
            score = max(score, float(match.max()))
    score = min(score, 1.0)
    return score >= FAULT_THRESHOLD, score
