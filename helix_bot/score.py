"""Read the yellow desktop score and verify it across successive frames."""

from pathlib import Path

import cv2
import numpy as np


def glyphs(hsv):
    crop = hsv[82:123, 10:108]
    yellow = cv2.inRange(crop, (22, 138, 213), (42, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
    found = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (2 <= y <= 9 and 25 <= h <= 34 and 4 <= w <= 25 and area > 100):
            continue
        digit = (labels[y : y + h, x : x + w] == index).astype(np.float32)
        norm = cv2.resize(digit, (24, 32), interpolation=cv2.INTER_AREA) >= 0.5
        found.append((x, w, norm))
    return sorted(found, key=lambda element: element[0])


class HelixScore:
    def __init__(self):
        with np.load(Path(__file__).with_name("assets") / "desktop-score-digits.npz") as archive:
            self.samples = archive["glyphs"]
            self.labels = archive["labels"]
            self.widths = archive["widths"]

    def read(self, hsv):
        group = glyphs(hsv)
        if not group or len(group) > 4 or group[0][0] > 13:
            return None
        out = []
        right = None
        for x, w, mask in group:
            if right is not None and not 0 <= x - right <= 15:
                return None
            different = np.logical_xor(self.samples, mask).sum(axis=(1, 2)) / np.maximum(
                1, np.logical_or(self.samples, mask).sum(axis=(1, 2))
            )
            different += 0.018 * abs(self.widths - w)
            idx = int(np.argmin(different))
            if (
                different[idx] > 0.24
                or np.min(different[self.labels != self.labels[idx]]) - different[idx] < 0.055
            ):
                return None
            out.append(int(self.labels[idx]))
            right = x + w
        return int("".join(map(str, out)))


class ScoreLatch:
    def __init__(self):
        self.score = 0
        self.last = None
        self.same = 0

    def observe(self, value):
        if value is None or value < self.score or value > self.score + 60:
            self.last = None
            self.same = 0
            return False
        self.same = self.same + 1 if value == self.last else 1
        self.last = value
        if self.same >= 3 and value > self.score:
            self.score = value
            return True
        return False
