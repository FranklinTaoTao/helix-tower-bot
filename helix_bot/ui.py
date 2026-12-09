"""Template matching for supported game dialogs."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class UIAction:
    kind: str
    x: float
    y: float
    confidence: float


class HelixScreen:
    """Only recognized skip and close controls can dismiss a dialog."""

    def __init__(self):
        with np.load(Path(__file__).with_name("assets") / "desktop-ui-templates.npz") as data:
            self.templates = {name: data[name].copy() for name in data.files}
        self.previous = None
        self.previous_point = None
        self.stable = 0
        self.last_click = -100.0

    def position(self, gray, name, roi, threshold):
        x, y, right, bottom = roi
        score, position = self.match(gray[y:bottom, x:right], name)
        if score < threshold:
            return None
        h, w = self.templates[name].shape
        return x + position[0] + w / 2, y + position[1] + h / 2, score

    def inspect(self, frame, allow_restart=False):
        if frame.shape[:2] != (610, 318):
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # The video ad can dim the upper half of the card. Its white
        # footer still distinguishes the smaller ad X from the gift X.
        card = gray[192:498, 38:279]
        white_footer = (
            np.mean(gray[335:490, 42:63] > 211) >= 0.90
            and np.mean(gray[335:490, 252:277] > 211) >= 0.90
            and np.mean(gray[335:490, 42:278] > 211) >= 0.72
        )
        if np.mean(card > 211) >= 0.47 or white_footer:
            ad = self.position(gray, "ad_close", (244, 139, 285, 185), 0.83)
            if ad:
                return UIAction("close_ad", *ad)
        skin = self.position(gray, "skin_title", (92, 194, 224, 246), 0.92)
        if skin:
            close = self.position(gray, "skin_close", (244, 181, 294, 232), 0.90)
            if close:
                return UIAction("close_skin", *close)
        gift = self.position(gray, "gift_title", (65, 90, 253, 164), 0.88)
        daily = self.position(gray, "daily_title", (65, 92, 250, 166), 0.9)
        if gift or daily:
            close = self.position(gray, "gift_close", (259, 148, 312, 209), 0.88)
            if close:
                return UIAction("close_gift" if gift else "close_daily_reward", *close)
        coins = self.position(gray, "coins_title", (55, 105, 264, 167), 0.87)
        if coins:
            skip = self.position(gray, "coins_skip", (108, 477, 210, 521), 0.85)
            if skip:
                return UIAction("skip_coins", *skip)
        title = self.position(gray, "continue_title", (110, 104, 201, 157), 0.91)
        if title and np.mean(gray[250:450, 90:229]) < 157:
            offer = self.position(gray, "continue_offer", (70, 345, 245, 443), 0.95)
            skip = self.position(
                gray, "continue_skip", (109, 453, 210, 495), 0.85 if offer else 0.88
            )
            if skip:
                return UIAction("skip_continue", *skip)
        if allow_restart:
            board = self.position(gray, "leaderboard", (25, 188, 104, 226), 0.87)
            restart = self.position(gray, "restart_button", (98, 446, 225, 492), 0.88)
            if board and restart:
                return UIAction("restart", *restart)
        return None

    def match(self, grey, name):
        template = self.templates[name]
        if grey.shape[0] < template.shape[0] or grey.shape[1] < template.shape[1]:
            return 0.0, (0, 0)
        result = cv2.matchTemplate(grey, template, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, position = cv2.minMaxLoc(result)
        return confidence, position

    def ready(self, action, t):
        kind = action.kind if action else None
        point = (action.x, action.y) if action else None
        unmoved = bool(
            point
            and self.previous_point
            and abs(point[0] - self.previous_point[0]) + abs(point[1] - self.previous_point[1]) < 8
        )
        self.stable = self.stable + 1 if kind and kind == self.previous and unmoved else 1
        self.previous = kind
        self.previous_point = point
        return action is not None and self.stable >= 3 and t - self.last_click > 1.0

    def clicked(self, t):
        self.last_click = t
        self.stable = 0
