"""Display live tower detections without sending game input."""

from argparse import ArgumentParser
from math import ceil
from time import monotonic

import cv2
import numpy as np
from Xlib.error import XError

from .flight import BASE_CONTACT, LAYER_CLEARANCE, FlightTracker
from .policy import WORLD_ANGLES, bands, erode, pad, visible_openings
from .tower import TowerVision
from .vision import HEIGHT, PLAY_TOP, RING_SPACING, VERTICAL_VANISH, WIDTH, projection
from .x11 import GameWindow

TITLE = "Helix live detection"
BACKGROUND = (27, 24, 22)
TEXT = (245, 241, 236)
COLORS = np.array(
    [
        (114, 109, 105),  # Unverified
        (107, 239, 105),  # Opening
        (250, 206, 81),  # Safe landing
        (56, 126, 255),  # Orange floor
        (231, 107, 247),  # Wall
    ],
    dtype=np.uint8,
)
BALL_COLOR = (98, 230, 255)
THETA = np.deg2rad(WORLD_ANGLES)
FRONT = np.abs(WORLD_ANGLES) <= 88
CANVAS_WIDTH, LEFT, TOP = 424, 16, 24
PLOT_LEFT = (CANVAS_WIDTH - WIDTH) // 2
PANEL_BOTTOM = TOP + HEIGHT - PLAY_TOP
CANVAS_HEIGHT = PANEL_BOTTOM + 113
STRIP_LEFT = 112
STRIP_WIDTH = CANVAS_WIDTH - STRIP_LEFT - LEFT


def label(canvas, message, position, scale=0.54, color=TEXT):
    cv2.putText(canvas, message, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def sector_types(frame, index):
    _, safe, _ = bands(frame, index)
    opening = pad(erode(visible_openings(frame, index)[None, :], 2)[0], 2)
    floor = (frame.profile[index, :, 1] >= 0.20) & (frame.confidence[index] >= 0.42)
    return np.select((frame.walls[index] > 0, floor, opening, safe), (4, 3, 1, 2))


def draw_ring(canvas, frame, index, sectors):
    axis = frame.rings[index]
    for terrain in (1, 2, 3, 4):
        radius = 0.985 if terrain == 1 else 0.90
        x, y = projection(axis, radius, THETA)
        xy = np.rint(np.column_stack([x, y - PLAY_TOP])).astype(np.int32)
        visible = FRONT & (x >= 3) & (x < WIDTH - 3) & (y > PLAY_TOP + 4) & (y < HEIGHT - 3)
        mask = visible & (sectors == terrain)
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        color = tuple(map(int, COLORS[terrain]))
        for first, last in edges:
            points = xy[first:last]
            if len(points) > 1:
                cv2.polylines(canvas, [points], False, (32, 26, 30), 5, cv2.LINE_AA)
                cv2.polylines(canvas, [points], False, color, 3, cv2.LINE_AA)
            else:
                cv2.circle(canvas, tuple(points[0]), 3, color, -1, cv2.LINE_AA)
            if terrain == 4:
                middle = (first + last) // 2
                height = frame.walls[index, middle]
                top = VERTICAL_VANISH - 1 / (1 / (VERTICAL_VANISH - axis) - height * RING_SPACING)
                tx, ty = projection(top, 0.90, THETA[middle])
                endpoint = (round(float(tx)), round(float(ty)) - PLAY_TOP)
                cv2.line(canvas, tuple(xy[middle]), endpoint, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, endpoint, 3, color, -1, cv2.LINE_AA)


def render(frame, motion, unavailable=False):
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), BACKGROUND, np.uint8)
    label(canvas, "View only", (CANVAS_WIDTH - 86, 17), 0.44, (182, 175, 164))
    plot = canvas[TOP:PANEL_BOTTOM, PLOT_LEFT : PLOT_LEFT + WIDTH]
    rings = []
    if frame is not None and frame.ball is not None:
        if frame.ids is not None and np.isfinite(frame.ball_level):
            ring = (
                ceil(frame.ball_level - LAYER_CLEARANCE)
                if motion is None
                else ceil(motion.level - BASE_CONTACT - (0.065 if motion.speed < 0 else 0.0))
            )
            hits = np.flatnonzero(
                (frame.ids >= ring) & (frame.ids <= ring + 1) & (frame.evidence >= 0.11)
            )
            for index in hits:
                sectors = sector_types(frame, index)
                draw_ring(plot, frame, index, sectors)
                rings.append((int(frame.ids[index]), sectors))
        ball = (frame.ball[0], frame.ball[1] - PLAY_TOP)
        cv2.circle(plot, ball, 14, BALL_COLOR, 2, cv2.LINE_AA)
        cv2.circle(plot, ball, 2, BALL_COLOR, -1, cv2.LINE_AA)

    cv2.line(canvas, (LEFT, PANEL_BOTTOM), (CANVAS_WIDTH - LEFT, PANEL_BOTTOM), (56, 50, 47), 1)
    entries = zip(
        ("Ball", "Opening", "Safe landing", "Orange floor", "Wall", "Unverified"),
        (BALL_COLOR, *COLORS[1:], COLORS[0]),
    )
    for i, (text, color) in enumerate(entries):
        row, column = divmod(i, 3)
        x, y = LEFT + 138 * column, PANEL_BOTTOM + 16 + 21 * row
        bgr = tuple(map(int, color))
        cv2.circle(canvas, (x + 5, y), 4, bgr, -1, cv2.LINE_AA)
        label(canvas, text, (x + 16, y + 5), 0.48)
    if not rings:
        status = (
            "Game window unavailable"
            if unavailable
            else "Tracking ball and rings"
            if frame and frame.active
            else "Waiting for gameplay"
        )
        label(canvas, status, (LEFT, PANEL_BOTTOM + 70), 0.60)
    else:
        x = STRIP_LEFT
        center = x + STRIP_WIDTH // 2
        for row, (ring, sectors) in enumerate(rings):
            y = PANEL_BOTTOM + 51 + 22 * row
            tag = "Next" if row == 0 else "Following"
            label(canvas, f"{tag} #{ring}", (LEFT, y + 11), 0.43)
            strip = cv2.resize(
                COLORS[sectors][None, :], (STRIP_WIDTH, 1), interpolation=cv2.INTER_NEAREST
            )
            canvas[y : y + 13, x : x + STRIP_WIDTH] = strip
            cv2.line(canvas, (center, y), (center, y + 12), TEXT, 1, cv2.LINE_AA)
        label(canvas, "-180", (x, PANEL_BOTTOM + 103), 0.39)
        label(canvas, "Ball bearing", (center - 36, PANEL_BOTTOM + 103), 0.39)
        label(canvas, "+180", (x + STRIP_WIDTH - 32, PANEL_BOTTOM + 103), 0.39)
    return canvas


def window_layout(game):
    screen = game.display.screen()
    origin = game.root.translate_coords(game.window, 0, 0)
    left = max(0, origin.x - 28)
    right = max(0, screen.width_in_pixels - origin.x - WIDTH - 28)
    side = max(left, right)
    width_limit = side if side >= 380 else screen.width_in_pixels - 24
    scale = min(1.0, width_limit / CANVAS_WIDTH, (screen.height_in_pixels - 74) / CANVAS_HEIGHT)
    width, height = round(CANVAS_WIDTH * scale), round(CANVAS_HEIGHT * scale)
    x = (origin.x - width - 16 if left >= right else origin.x + WIDTH + 16) if side >= 380 else 12
    y = max(24, min(origin.y, screen.height_in_pixels - height - 37))
    return max(8, x), y, width, height


def run(fps):
    cv2.setNumThreads(1)
    game = GameWindow()
    try:
        detector = TowerVision(full_circle=True)
        flight = FlightTracker()
        x, y, width, height = window_layout(game)
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        deadline = monotonic()
        first = True
        while True:
            try:
                start = monotonic()
                image = game.capture()
                stamp = (start + monotonic()) / 2
                frame = detector.observe(image)
                canvas = render(frame, flight.update(stamp, frame))
            except (RuntimeError, ValueError, XError):
                detector.reset()
                flight.samples.clear()
                canvas = render(None, None, unavailable=True)
            cv2.imshow(TITLE, cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA))
            if first:
                cv2.moveWindow(TITLE, x, y)
                print(f"{TITLE} is open. Target {fps:g} FPS. Read-only game capture.", flush=True)
                first = False
            deadline = max(deadline + 1 / fps, monotonic())
            key = cv2.waitKey(max(1, round((deadline - monotonic()) * 1000)))
            try:
                visible = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                visible = False
            if key in (27, ord("q")) or not visible:
                break
    finally:
        cv2.destroyAllWindows()
        game.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=float, default=30.0)
    options = parser.parse_args()
    if not 1 <= options.fps <= 60:
        parser.error("--fps must be between 1 and 60")
    run(options.fps)


if __name__ == "__main__":
    main()
