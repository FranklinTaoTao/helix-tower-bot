"""Calibrated screen projection, ball detection, and ring registration."""

import cv2
import numpy as np

WIDTH, HEIGHT = 318, 610
CENTER_X, CENTER_Y = 158.8, 327.5
PLAY_TOP = 45
# Pinhole model fitted to rim edges in the first Linux round. The outer
# platform radius is one world unit. Ring spacing is uniform in inverse depth.
VERTICAL_VANISH = 1011.36
FOCAL_LENGTH, RING_HALF_WIDTH = 487.39, 125.54
INNER_RADIUS, BALL_RADIUS_IN_PLANE = 0.512, 0.60
RING_DEPTH, RING_SPACING = 5.05735e-5, 2.943e-4
HORIZONTAL_VANISH = CENTER_Y - FOCAL_LENGTH**2 / (VERTICAL_VANISH - CENTER_Y)
DEPTH_PER_PIXEL = (VERTICAL_VANISH - CENTER_Y) / (
    np.hypot(VERTICAL_VANISH - CENTER_Y, FOCAL_LENGTH) * FOCAL_LENGTH
)
SHAFT_RADIUS_SLOPE = INNER_RADIUS * RING_HALF_WIDTH / (VERTICAL_VANISH - 250)
SHAFT_SILHOUETTE = SHAFT_RADIUS_SLOPE / np.sqrt(
    1 - ((VERTICAL_VANISH - HORIZONTAL_VANISH) * DEPTH_PER_PIXEL * SHAFT_RADIUS_SLOPE) ** 2
)
BONUS_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
TEXT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


def projection(axis_y, radius, angle):
    width = RING_HALF_WIDTH * (VERTICAL_VANISH - axis_y) / (VERTICAL_VANISH - 250)
    near = DEPTH_PER_PIXEL * width * radius * np.cos(angle)
    return np.broadcast_arrays(
        CENTER_X + width * radius * np.sin(angle) / (1 - near),
        (axis_y - HORIZONTAL_VANISH * near) / (1 - near),
    )


def rating_map(mask, coordinates):
    return cv2.remap(
        mask, *coordinates, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def outside_shaft(x, y):
    """Check whether a rear sample is beyond the projected shaft silhouette."""
    return np.abs(x - CENTER_X) > SHAFT_SILHOUETTE * (VERTICAL_VANISH - y) + 3


def find_ball(hsv, previous, known=None, max_step=34):
    """Find the bright head in a narrow strip along the axis of motion."""
    x0, x1 = 146, 172
    y0, y1 = 82, 579
    hue, saturation, value = cv2.split(hsv[y0:y1, x0:x1])
    cyan = (hue >= 75) & (hue <= 109)
    highlight = (cyan & (value >= 243) & (saturation <= 114)).astype(np.float32)
    glint = cv2.GaussianBlur(highlight, (7, 7), 1.45)
    head_color = (cyan & (value >= 215) & (saturation >= 42)).astype(np.float32)
    colored = cv2.boxFilter(head_color, -1, (9, 9), normalize=True)
    # Trails and cyan platforms can have more blue pixels than the ball.
    # A candidate needs the head's compact specular highlight and blue halo.
    score = glint * (0.65 + colored)
    score -= 0.036 * np.abs(np.arange(x0, x1) - CENTER_X)
    if known is not None:
        score[known[y0:y1, x0:x1] == 0] = -1
    if previous is not None:
        change = np.abs(np.arange(y0, y1) - previous[1])
        score -= np.minimum(0.12, np.maximum(0, change - 27) * 0.0022)[:, None]
        score[change > max_step] = -1
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    if best < 0.119 or colored[y, x] < 0.21:
        return None
    return x + x0, min(y + y0 + 2, y1 - 1)


def playing(hsv):
    score = hsv[82:123, 9:87]
    yellow = cv2.inRange(score, (22, 138, 213), (42, 255, 255))
    _, _, parts, _ = cv2.connectedComponentsWithStats(yellow)
    return any(y <= 10 and h >= 23 and size >= 90 for _, y, _, h, size in parts[1:])


def interface_mask(hsv, frame, label):
    """Ignore transient score bonuses and the caption plus avatar on the right."""
    yellow = cv2.inRange(hsv, (22, 109, 194), (44, 255, 255))
    yellow[:125] = 0
    covered = cv2.dilate(yellow, BONUS_KERNEL)
    # A black-hat filter picks up the dark caption strokes on varying shades
    # of the white column. The thumbnail below the caption changes per player.
    strip = cv2.cvtColor(frame[114:493, 185:230], cv2.COLOR_BGR2GRAY)
    strokes = cv2.morphologyEx(strip, cv2.MORPH_BLACKHAT, TEXT_KERNEL)
    matches = cv2.matchTemplate(strokes[:, 9:38], label, cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (x, y) = cv2.minMaxLoc(matches)
    if correlation < 0.52:
        return covered, None
    x, y = x + 194, y + 114
    popup = (x - 7, y - 2, x + 28, y + 43)
    cv2.rectangle(covered, popup[:2], popup[2:], 255, cv2.FILLED)
    return covered, popup


def frame_masks(hsv, covered):
    hue, saturation, value = cv2.split(hsv)
    orange = (hue <= 23) & (saturation > 127) & (value > 130)
    orange[:126] = False
    orange[covered > 0] = False
    cyan = (hue >= 72) & (hue <= 105) & (saturation > 103) & (value > 136)
    # The character and tower cast broad grey shadows. On this capture
    # those shadows are lighter than the rendered charcoal platform faces.
    black = (saturation < 36) & (value >= 31) & (value <= 72)
    solid = black | orange | cyan
    solid[:PLAY_TOP] = False
    # The grey backdrop reaches charcoal brightness at the bottom edge.
    solid[579:, :62] = False
    solid[579:, 257:] = False
    known = (covered == 0).astype(np.float32)
    return solid.astype(np.float32), orange.astype(np.uint8), known


class RingDetector:
    def __init__(self):
        self.angles = np.deg2rad(np.arange(-88, 89, 2, dtype=np.float32))
        self.axis = np.arange(61, 554)
        axis_column = self.axis[:, None]
        bottom = axis_column + RING_DEPTH * (VERTICAL_VANISH - axis_column) ** 2 / (
            1 + RING_DEPTH * (VERTICAL_VANISH - axis_column)
        )
        x, y = projection(axis_column, INNER_RADIUS, self.angles)
        ox, oy = projection(bottom, 1, self.angles)
        near = np.cos(self.angles) > 0.30
        self.inner_edge = [self.maps(x, y + shift) for shift in (-7, -3, 2, 6)]
        self.outer_edge = [self.maps(ox, oy + shift) for shift in (-7, -3, 2, 6)]
        self.edge_visibility = (
            near & (y > PLAY_TOP + 10) & (y < HEIGHT - 16) & (x > 3) & (x < WIDTH - 4)
        )
        self.outer_visibility = (
            near & (oy > PLAY_TOP + 10) & (oy < HEIGHT - 10) & (ox > 5) & (ox < WIDTH - 6)
        )
        period = np.arange(160) * (RING_SPACING / 160)
        depth_offsets = RING_SPACING * np.arange(2, 10)
        candidate_y = VERTICAL_VANISH - 1 / (period[:, None] + depth_offsets)
        self.grid_visible = (candidate_y >= self.axis[0]) & (candidate_y <= self.axis[-1])
        self.grid_index = np.clip(
            np.rint(candidate_y).astype(int) - self.axis[0], 0, len(self.axis) - 1
        )
        self.previous_phase = None

    @staticmethod
    def maps(x, y):
        return tuple(np.ascontiguousarray(p, dtype=np.float32) for p in (x, y))

    @staticmethod
    def edge_score(solid, known, maps, visible, rising):
        before_far, before, after, after_far = [rating_map(solid, m) for m in maps]
        inside, outside = (
            ((after, after_far), (before, before_far))
            if rising
            else ((before, before_far), (after, after_far))
        )
        known_edge = np.minimum(rating_map(known, maps[1]), rating_map(known, maps[2]))
        strength = np.minimum(*inside) * (1 - np.maximum(*outside)) * known_edge
        return np.sum(strength * visible, axis=1) / np.maximum(1, visible.sum(axis=1))

    def locate(self, solid, known):
        inner = self.edge_score(solid, known, self.inner_edge, self.edge_visibility, rising=True)
        outer = self.edge_score(solid, known, self.outer_edge, self.outer_visibility, rising=False)
        evidence = 1.4 * inner + 0.82 * outer
        evidence = cv2.GaussianBlur(evidence[:, None], (1, 5), 0.9)[:, 0]
        lookup = evidence[self.grid_index] * self.grid_visible
        # The same projection must explain multiple rings. With poor evidence
        # the controller surfaces are withheld, even if an ideal grid exists.
        ordered = np.sort(lookup, axis=1)[:, ::-1]
        fit = ordered[:, 0] + 0.85 * ordered[:, 1] + 0.68 * ordered[:, 2] + 0.38 * ordered[:, 3]
        if self.previous_phase is not None:
            distance = np.abs(np.arange(len(fit)) - self.previous_phase)
            fit -= 0.07 * np.minimum(distance, len(fit) - distance) / 80
        phase = int(np.argmax(fit))
        if ordered[phase, 1] < 0.10 or fit[phase] < 0.47:
            self.previous_phase = None
            return None
        self.previous_phase = phase
        return phase, evidence, inner, outer
