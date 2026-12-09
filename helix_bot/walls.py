"""Detect orange fins by sampling volume above the projected platform surface."""

import cv2
import numpy as np

from .vision import (
    HEIGHT,
    INNER_RADIUS,
    PLAY_TOP,
    RING_DEPTH,
    RING_SPACING,
    VERTICAL_VANISH,
    WIDTH,
    outside_shaft,
    projection,
)

ELEVATIONS = np.arange(0.16, 1.02, 0.10, dtype=np.float32)
RADII = np.array([0.57, 0.64, 0.72, 0.80, 0.88, 0.96], dtype=np.float32)
TALL_ORANGE = np.ones((105, 1), np.uint8)
PIXEL_MARGIN = np.ones((3, 3), np.uint8)
ANGULAR_CONTINUITY = np.ones((1, 3), np.uint8)


def tall_orange_mask(orange):
    # Regular sectors are born below the wall's minimum visible span in
    # the main play area of this calibrated 318 x 610 view.
    return cv2.morphologyEx(orange, cv2.MORPH_OPEN, TALL_ORANGE)


def flat_footprint(ring_axes, angles, floors):
    """Project confirmed orange floors and their thickness into the image."""
    footprint = np.zeros((HEIGHT, WIDTH), np.uint8)
    for axis, row in zip(ring_axes, floors):
        spans = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        spans = spans[spans[:, 1] - spans[:, 0] >= 2]
        if not len(spans):
            continue
        bottom = VERTICAL_VANISH - 1 / (1 / (VERTICAL_VANISH - axis) + RING_DEPTH)

        def points(height, radius):
            return np.rint(np.column_stack(projection(height, radius, angles))).astype(np.int32)

        inner = points(axis, INNER_RADIUS)
        outer = points(axis, 1.0)
        inner_bottom = points(bottom, INNER_RADIUS)
        outer_bottom = points(bottom, 1.0)
        for first, end in spans:
            arc = slice(first, end)
            top = np.concatenate((inner[arc], outer[arc][::-1]))
            rim = np.concatenate((outer[arc], outer_bottom[arc][::-1]))
            cv2.fillPoly(footprint, [top], 1)
            cv2.fillPoly(footprint, [rim], 1)
            for edge in (first, end - 1):
                side = np.array([inner[edge], outer[edge], outer_bottom[edge], inner_bottom[edge]])
                cv2.fillConvexPoly(footprint, side, 1)
    return cv2.dilate(footprint, PIXEL_MARGIN)


def wall_profile(orange, known, ring_axes, angles, floors=None):
    """Return the observed height of each fin above its base ring."""
    result = np.zeros((len(ring_axes), len(angles)), np.float32)
    if not cv2.countNonZero(orange):
        return result
    tall = tall_orange_mask(orange)
    depths = 1 / (VERTICAL_VANISH - ring_axes)
    q = depths[:, None] - RING_SPACING * ELEVATIONS[None, :]
    height_axes = VERTICAL_VANISH - 1 / q
    x, y = projection(
        height_axes[:, :, None, None], RADII[None, None, None, :], angles[None, None, :, None]
    )
    valid = (x >= 4) & (x < WIDTH - 4) & (y > PLAY_TOP + 3) & (y < HEIGHT - 7)
    valid &= (np.cos(angles[None, None, :, None]) >= -1e-5) | outside_shaft(x, y)
    xy_shape = x.shape
    # Flatten for a single remap per image. A bin must show orange over
    # several heights and radial samples, so a flat platform below it
    # cannot be mistaken for a vertical fin on that same ring.
    shape = (x.shape[0] * x.shape[1], x.shape[2] * x.shape[3])
    maps = (
        np.ascontiguousarray(x.reshape(shape), dtype=np.float32),
        np.ascontiguousarray(y.reshape(shape), dtype=np.float32),
    )
    seen = cv2.remap(known, *maps, cv2.INTER_LINEAR).reshape(xy_shape) > 0.85
    # Short fins may fail the tall silhouette filter. Confirm the raw
    # orange at the same radii across three consecutive heights near base.
    short_shape = (xy_shape[0], 3, xy_shape[2], xy_shape[3])
    short_maps = tuple(
        np.ascontiguousarray(axis.reshape(xy_shape)[:, :3].reshape(-1, shape[1])) for axis in maps
    )
    raw = cv2.remap(orange, *short_maps, cv2.INTER_LINEAR).reshape(short_shape) != 0
    rays = (raw & seen[:, :3] & valid[:, :3]).all(axis=1)
    if floors is not None and (rays.sum(axis=-1) >= 2).any() and floors.any():
        flat = flat_footprint(ring_axes, angles, floors)
        covered = cv2.remap(flat, *short_maps, cv2.INTER_LINEAR).reshape(short_shape) > 0
        # Two radial rays must show elevated orange outside the image of a
        # known flat floor. Color inside that projection cannot prove a fin.
        rays &= (~covered).any(axis=1)
    short = rays.sum(axis=-1) >= 2
    # Avoid matching adjacent layers near the tangent, where the projected
    # radius samples are tightly packed. Reject isolated angular hits.
    short &= np.abs(angles) < np.deg2rad(70)
    short = cv2.morphologyEx(short.astype(np.uint8), cv2.MORPH_OPEN, ANGULAR_CONTINUITY).astype(
        bool
    )
    result[short] = float(ELEVATIONS[2]) + 0.05
    if cv2.countNonZero(tall):
        red = cv2.remap(tall, *maps, cv2.INTER_LINEAR).reshape(xy_shape)
        strong = ((red > 0.68) & seen & valid).sum(axis=-1) >= 3
        # Require a continuous visible base or low portion of the fin.
        bottom = strong[:, :3, :].any(axis=1)
        for k, elevation in enumerate(ELEVATIONS[3:], 3):
            coherent = strong[:, k - 3 : k + 1, :].all(axis=1) & bottom
            result[coherent] = float(elevation) + 0.05
    return result


class WallMemory:
    """Keep briefly occluded fins registered to their ring and tower bearing."""

    def __init__(self, hold=0.20):
        self.hold = hold
        self._rings = {}

    def reset(self):
        self._rings.clear()

    def update(self, ids, walls, now, yaw_degrees):
        if ids is None or walls is None:
            return walls
        heading = round(yaw_degrees / 2)
        world = (np.arange(walls.shape[1]) - walls.shape[1] // 2 - heading) % 180
        fused = walls.copy()
        for i, ring in enumerate(ids):
            recent = self._rings.get(int(ring))
            seen = walls[i] > 0
            if recent is None:
                if not seen.any():
                    continue
                heights = np.zeros(180, np.float32)
                stamps = np.full(180, -np.inf)
                self._rings[int(ring)] = recent = (heights, stamps)
            heights, stamps = recent
            stale = now - stamps > self.hold
            heights[stale] = 0
            heights[world[seen]] = walls[i, seen]
            stamps[world[seen]] = now
            fused[i] = np.maximum(fused[i], heights[world])
        self._rings = {
            ring: data for ring, data in self._rings.items() if now - data[1].max() <= self.hold
        }
        return fused
