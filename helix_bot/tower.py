"""Register the tower in each frame and compare its angular terrain profiles."""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .vision import (
    BALL_RADIUS_IN_PLANE,
    DEPTH_PER_PIXEL,
    HEIGHT,
    HORIZONTAL_VANISH,
    PLAY_TOP,
    RING_DEPTH,
    RING_HALF_WIDTH,
    RING_SPACING,
    VERTICAL_VANISH,
    WIDTH,
    RingDetector,
    find_ball,
    frame_masks,
    interface_mask,
    outside_shaft,
    playing,
    projection,
    rating_map,
)
from .walls import wall_profile

ANGLE_STEP = 2.0
WORLD_BINS = 180
RING_SLOTS = np.arange(2, 10)
CONTACT_NEAR = DEPTH_PER_PIXEL * RING_HALF_WIDTH * BALL_RADIUS_IN_PLANE / (VERTICAL_VANISH - 250)
CONTACT_HEIGHT_FACTOR = 1 - CONTACT_NEAR * (VERTICAL_VANISH - HORIZONTAL_VANISH)
FRONT_FACE_DEPTHS = RING_DEPTH * np.array([0.34, 0.66], dtype=np.float32)
SIDE_RIM_DEPTHS = RING_DEPTH * np.array([0.0, 0.20, 0.38], dtype=np.float32)
SIDE_RIM_RADII = np.array([0.96, 0.985], dtype=np.float32)
RIM_NEIGHBORS = np.ones((1, 21), dtype=np.uint8)
RIM_CONTINUITY = np.ones((1, 3), dtype=np.uint8)


def relative_height(y):
    """Convert a ball center at its fixed radius to height in units of ring spacing."""
    q = CONTACT_HEIGHT_FACTOR / (VERTICAL_VANISH - y) + CONTACT_NEAR
    return q / RING_SPACING


@dataclass
class TowerFrame:
    active: bool
    ball: tuple | None = None
    phase: float | None = None
    ids: np.ndarray | None = None
    rings: np.ndarray | None = None
    profile: np.ndarray | None = None
    confidence: np.ndarray | None = None
    evidence: np.ndarray | None = None
    charcoal: np.ndarray | None = None
    walls: np.ndarray | None = None
    clear_surface: np.ndarray | None = None

    @property
    def ball_level(self):
        if self.ball is not None and self.phase is not None:
            return relative_height(self.ball[1]) - self.phase
        return np.nan


class TowerVision:
    def __init__(self, full_circle=False):
        self.detector = RingDetector()
        self.angles = (
            np.deg2rad(np.arange(-180, 180, ANGLE_STEP, dtype=np.float32))
            if full_circle
            else self.detector.angles
        )
        self.rear = np.cos(self.angles) < -1e-5
        self.label = cv2.imread(
            str(Path(__file__).with_name("assets") / "overtake-label-template.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        if self.label is None:
            raise RuntimeError("Missing overtake caption template")
        self.reset()

    def reset(self):
        self.ball = None
        self.phase = None
        self.detector.previous_phase = None

    def rim_material(self, axis_y, angles, charcoal, background, known):
        """Read dark platform faces and visible background at the rim."""
        depth = 1 / (VERTICAL_VANISH - axis_y)
        face_y = VERTICAL_VANISH - 1 / (depth[:, None] + FRONT_FACE_DEPTHS)
        x, y = projection(face_y[:, :, None], 1.0, angles)
        visible = (
            (x >= 4) & (x < WIDTH - 4) & (y >= PLAY_TOP + 10) & (y < 579) & (np.abs(angles) < 1.18)
        )
        maps = self.detector.maps(x.reshape(-1, len(angles)), y.reshape(-1, len(angles)))
        dark = rating_map(charcoal, maps).reshape(x.shape) >= 0.80
        unmasked = rating_map(known, maps).reshape(x.shape) > 0.85
        empty = rating_map(background, maps).reshape(x.shape) >= 0.85
        known_rim = visible & unmasked
        return (known_rim & dark).all(axis=1), (known_rim & empty).all(axis=1)

    def rim_openings(self, axis_y, background, material, known):
        """Check for visible background between solid rim sectors."""
        depth = 1 / (VERTICAL_VANISH - axis_y)
        heights = VERTICAL_VANISH - 1 / (depth[:, None] + SIDE_RIM_DEPTHS)
        x, y = projection(
            heights[:, :, None, None],
            SIDE_RIM_RADII[None, None, :, None],
            self.angles[None, None, None, :],
        )
        visible = (x >= 4) & (x < WIDTH - 4) & (y > PLAY_TOP + 10) & (y < 579)
        maps = self.detector.maps(x.reshape(-1, len(self.angles)), y.reshape(-1, len(self.angles)))
        empty = rating_map(background * known, maps).reshape(x.shape) >= 0.85
        empty = (empty & visible).all(axis=(1, 2))
        solid = rating_map(material * known, maps).reshape(x.shape) >= 0.80
        solid = ((solid & visible).sum(axis=(1, 2)) >= 3).astype(np.uint8)
        left = cv2.dilate(solid, RIM_NEIGHBORS, anchor=(20, 0)).astype(bool)
        right = cv2.dilate(solid, RIM_NEIGHBORS, anchor=(0, 0)).astype(bool)
        bounded = (empty & left & right).astype(np.uint8)
        contiguous = cv2.morphologyEx(bounded, cv2.MORPH_OPEN, RIM_CONTINUITY).astype(bool)
        return contiguous & (abs(self.angles) <= np.deg2rad(94))

    def observe(self, frame, hsv=None):
        h, w = frame.shape[:2]
        if (w, h) != (WIDTH, HEIGHT):
            raise ValueError(f"Tower projection is calibrated for {WIDTH} x {HEIGHT} frames")
        if hsv is None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if not playing(hsv):
            self.reset()
            return TowerFrame(False)
        covered, _ = interface_mask(hsv, frame, self.label)
        solid, orange, known = frame_masks(hsv, covered)
        self.ball = find_ball(hsv, self.ball, known)
        location = self.detector.locate(solid, known)
        if location is None:
            return TowerFrame(True, self.ball)
        phase, evidence, _, _ = location
        fraction = phase / len(self.detector.grid_visible)
        if self.phase is None:
            self.phase = fraction
        else:
            self.phase += (fraction - self.phase + 0.5) % 1 - 0.5
        ids = RING_SLOTS - round(self.phase - fraction)
        ring_indices = self.detector.grid_index[phase]
        on_screen = self.detector.grid_visible[phase]
        angles = self.angles
        # The fitted disk profile allows us to compare the same angular
        # samples even as the camera moves and the projection changes size.
        axis_y = VERTICAL_VANISH - 1 / (RING_SPACING * (fraction + RING_SLOTS))
        samples = []
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        charcoal = ((saturation < 36) & (value >= 31) & (value <= 72)).astype(np.float32)
        charcoal[579:] = 0.0
        background = ((saturation <= 64) & (value >= 128)).astype(np.float32)
        orange = orange.astype(np.float32)
        for radius in (0.575, 0.65, 0.72, 0.80, 0.88, 0.945):
            x, y = projection(axis_y[:, None], radius, angles)
            visible = (x >= 4) & (x < WIDTH - 4) & (y >= PLAY_TOP + 10) & (y < 579)
            visible &= ~self.rear | outside_shaft(x, y)
            maps = self.detector.maps(x, y)
            valid = visible * rating_map(known, maps)
            occupied = rating_map(solid, maps)
            hazard = rating_map(orange, maps)
            black = rating_map(charcoal, maps)
            samples.append((occupied, hazard, black, valid))
        sampled = np.asarray(samples)
        coverage = sampled[:, 3].sum(axis=0)
        profile = (
            (sampled[:, :3] * sampled[:, 3:]).sum(axis=0) / np.maximum(coverage, 1)
        ).transpose(1, 2, 0)
        confidence = np.clip((coverage - 2.5) / 3.5, 0, 1)
        confidence *= (on_screen & (evidence[ring_indices] >= 0.11))[:, None]
        # Use rear color as a hazard observation. Confirm a rear landing or
        # opening when rotation brings that bearing into the foreground.
        confidence[:, self.rear] = np.minimum(confidence[:, self.rear], 0.59)
        # Interior rays through a gap can hit the far platform. A clear notch
        # at the fixed outer radius distinguishes the gap from that surface.
        rim_gap = self.rim_openings(axis_y, background, np.maximum(charcoal, orange), known)
        side = abs(angles) >= np.deg2rad(52)
        far_orange = (
            side & (confidence >= 0.42) & (profile[:, :, 1] >= 0.10) & (profile[:, :, 2] <= 0.12)
        )
        far_charcoal = (
            (confidence >= 0.82) & (profile[:, :, 1] <= 0.10) & (profile[:, :, 2] >= 0.22)
        )
        overlap = rim_gap & (far_orange | far_charcoal)
        floors = (profile[:, :, 1] >= 0.75) & (confidence >= 0.42) & ~overlap
        walls = wall_profile(orange, known, axis_y, angles, floors)
        walls[~on_screen] = 0.0
        profile[overlap & (walls == 0)] = 0.0
        # Use the unpainted rim as a second source of material evidence.
        # The planner still requires a verified, solid, non-orange top.
        dark_face, empty_rim = self.rim_material(axis_y, angles, charcoal, background, known)
        material = np.maximum(profile[:, :, 2], dark_face.astype(np.float32))
        # A cyan trail can cross a real opening. Only discount cyan where
        # both levels of the front rim show background behind the opening.
        occupied = profile[:, :, 0]
        clear_surface = np.where(
            empty_rim & (confidence >= 0.82) & (occupied <= 0.55),
            profile[:, :, 1] + profile[:, :, 2],
            occupied,
        )
        return TowerFrame(
            True,
            self.ball,
            self.phase,
            ids,
            axis_y,
            profile[:, :, :2],
            confidence,
            evidence[ring_indices],
            material,
            walls,
            clear_surface,
        )


class RingMemory:
    """Retain observed sectors in tower coordinates when they rotate out of view."""

    def __init__(self, hold=20.0):
        self.hold = hold
        self.reset()

    def reset(self):
        self.rings = {}

    def update(self, frame, now, yaw):
        if frame.ids is None:
            return frame
        profile = frame.profile.copy()
        confidence = frame.confidence.copy()
        charcoal = frame.charcoal.copy()
        clearance = frame.profile[:, :, 0] if frame.clear_surface is None else frame.clear_surface
        clear_surface = clearance.copy()
        world = (np.arange(WORLD_BINS) - round(yaw / ANGLE_STEP)) % WORLD_BINS
        for i, ring_id in enumerate(frame.ids):
            if ring_id not in self.rings:
                self.rings[ring_id] = (
                    np.zeros((WORLD_BINS, 4), np.float32),
                    np.full(WORLD_BINS, -np.inf),
                )
            material, stamps = self.rings[ring_id]
            seen = confidence[i] >= 0.82
            material[world[seen], :2] = profile[i, seen]
            material[world[seen], 2] = charcoal[i, seen]
            material[world[seen], 3] = clear_surface[i, seen]
            stamps[world[seen]] = now
            remembered = (now - stamps[world] <= self.hold) & (confidence[i] < 0.67)
            # Keep a directly observed orange surface authoritative even
            # if its surroundings are occluded and the terrain map is old.
            remembered &= ~((confidence[i] >= 0.42) & (profile[i, :, 1] >= 0.20))
            profile[i, remembered] = material[world[remembered], :2]
            charcoal[i, remembered] = material[world[remembered], 2]
            clear_surface[i, remembered] = material[world[remembered], 3]
            confidence[i, remembered] = 0.74
        self.rings = {
            ring: entry for ring, entry in self.rings.items() if now - entry[1].max() <= self.hold
        }
        return replace(
            frame,
            profile=profile,
            confidence=confidence,
            charcoal=charcoal,
            clear_surface=clear_surface,
        )


def angular_match(source, target, max_degrees=62, step=1.0, expected=0.0):
    """Estimate how much the shared, visible ring seams moved to the right."""
    if source.ids is None or target.ids is None:
        return None
    _, first, second = np.intersect1d(source.ids, target.ids, return_indices=True)
    if not len(first):
        return None
    profiles_a, profiles_b = source.profile[first], target.profile[second]
    weight_a, weight_b = source.confidence[first], target.confidence[second]
    positions = np.arange(profiles_a.shape[1])
    deltas = expected + np.arange(-max_degrees, max_degrees + step / 2, step)
    shift = positions[None, :] + deltas[:, None] / ANGLE_STEP
    valid = (shift >= 0) & (shift <= positions[-1])
    lo = np.clip(np.floor(shift).astype(int), 0, positions[-1] - 1)
    fraction = np.clip(shift - lo, 0, 1)
    interpolated = (
        profiles_b[:, lo] * (1 - fraction)[None, :, :, None]
        + profiles_b[:, lo + 1] * fraction[None, :, :, None]
    )
    weights = np.minimum(weight_b[:, lo], weight_b[:, lo + 1]) * weight_a[:, None, :] * valid
    residual = interpolated - profiles_a[:, None, :, :]
    loss = (residual**2 * [1.0, 0.62]).sum(axis=-1)
    amount = weights.sum(axis=(0, 2))
    costs = (weights * loss).sum(axis=(0, 2)) / np.maximum(amount, 1.0)
    costs[amount < 38] = np.inf
    # Prefer a smaller motion if a large shift removes the only useful seam
    # from the overlap. A real match still needs a clear minimum.
    costs += 0.00018 * np.abs(deltas - expected)
    i = int(np.argmin(costs))
    if not np.isfinite(costs[i]) or not 0 < i < len(deltas) - 1:
        return None
    offset = 0.0
    a, b, c = costs[i - 1 : i + 2]
    if np.isfinite([a, c]).all() and a + c > 2 * b + 1e-9:
        offset = np.clip((a - c) / (2 * (a + c - 2 * b)), -0.5, 0.5) * step
    away = np.abs(deltas - deltas[i]) >= 7
    ambiguity = float(np.min(costs[away]) - costs[i])
    if ambiguity < 0.0015:
        return None
    return float(deltas[i] + offset), float(costs[i]), ambiguity, float(amount[i])
