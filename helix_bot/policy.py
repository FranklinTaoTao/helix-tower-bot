"""Steer toward a verified gap or land on visible charcoal."""

from dataclasses import dataclass, replace
from math import ceil, floor

import cv2
import numpy as np

from .flight import BASE_CONTACT, GRAVITY, LAYER_CLEARANCE
from .tower import ANGLE_STEP, WORLD_BINS

GAIN = 1.055
VISIBLE_DELAY = 0.044
AIM_DEADLINE = 0.065
FRAME_INTERVAL = 1 / 60
LARGE_TURN_DELAY = 3 * FRAME_INTERVAL
SCOUT_PIXELS = 20
WALL_MARGIN = 8.0
REGRIP_SECONDS = 0.037
CENTER = 44  # -88 to +88 degrees, sampled every two degrees.
ANGLES = (np.arange(89) - CENTER) * ANGLE_STEP
WORLD_ANGLES = (np.arange(WORLD_BINS) - WORLD_BINS // 2) * ANGLE_STEP


@dataclass(frozen=True)
class Turn:
    ring: int
    kind: str
    pixels: int
    deadline: float
    horizon: float
    center_red: bool
    expected: tuple
    wall_blocked: bool = False
    drop_blocked: bool = False
    center_open: bool = False
    narrow_gap: bool = False
    drop_hazard: bool = False


def stroke_duration(pixels):
    """Time between the first and final pointer events."""
    distance = abs(pixels)
    return np.where(distance <= 4, 0.0, np.where(distance <= 20, FRAME_INTERVAL, LARGE_TURN_DELAY))


def stroke_positions(origin, target):
    """Ease larger drags over distinct input frames."""
    distance = target - origin
    if abs(distance) <= 4:
        return (target,)
    fractions = (0.5, 1.0) if abs(distance) <= 20 else (0.15625, 0.5, 0.84375, 1.0)
    return tuple(origin + round(distance * fraction) for fraction in fractions)


def angular_morphology(mask, degrees, operation):
    radius = round(degrees / ANGLE_STEP)
    data = (
        np.pad(mask, ((0, 0), (radius, radius)), mode="wrap")
        if mask.shape[1] == WORLD_BINS
        else mask
    )
    result = operation(
        data.astype(np.uint8),
        np.ones((1, 2 * radius + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return result[:, radius:-radius] if data.shape != mask.shape else result


def erode(mask, degrees):
    return angular_morphology(mask, degrees, cv2.erode)


def pad(mask, degrees):
    return angular_morphology(mask[None, :], degrees, cv2.dilate)[0]


def padded_wall(wall):
    return pad(wall, WALL_MARGIN)


def orange_on_both_sides(orange):
    """Check whether one short scouting stroke in either direction meets orange."""
    radius = round(SCOUT_PIXELS * GAIN / ANGLE_STEP)
    mode = "wrap" if len(orange) == WORLD_BINS else "constant"
    sectors = np.lib.stride_tricks.sliding_window_view(
        np.pad(orange, radius, mode=mode), 2 * radius + 1
    )
    return sectors[:, :radius].any(axis=1) & sectors[:, radius + 1 :].any(axis=1)


def scout_landing_hazards(frame, index, orange):
    flat = (frame.profile[index, :, 1] >= 0.20) & (frame.confidence[index] >= 0.42)
    return padded_wall(flat) | orange


def boxed_landings(frame, index, black, orange):
    blocked = scout_landing_hazards(frame, index, orange)
    step = round(SCOUT_PIXELS * GAIN / ANGLE_STEP)
    mode = "wrap" if len(blocked) == WORLD_BINS else "constant"
    # Test the actual scouting endpoints with the same clearance as a
    # live turn. An orange edge just beyond the endpoint still matters.
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(blocked, step, mode=mode), 2 * step + 1
    )
    return black & (orange_on_both_sides(orange) | (windows[:, 0] & windows[:, -1]))


def wall_sweep_clear(frame, flight):
    """Reject strokes that swing a visible fin through the ball."""
    count = frame.profile.shape[1]
    center = count // 2
    safe = np.ones(count, bool)
    if frame.walls is None or not frame.walls.any():
        return safe
    durations = stroke_duration(np.rint((np.arange(count) - center) * ANGLE_STEP / GAIN))
    for duration in (0.0, FRAME_INTERVAL, LARGE_TURN_DELAY):
        last = AIM_DEADLINE + duration
        phases = np.array([0.022, np.clip(-flight.speed / GRAVITY, 0.022, last), last])
        heights = flight.level + flight.speed * phases + 0.5 * GRAVITY * phases**2
        lo, hi = heights.min() - 0.075, heights.max() + 0.075
        wall = np.any(
            (frame.walls > 0)
            & (lo <= frame.ids[:, None] + 0.035)
            & (hi >= frame.ids[:, None] - frame.walls),
            axis=0,
        )
        if not wall.any():
            continue
        inflated = padded_wall(wall)
        for i in np.flatnonzero(durations == duration):
            if i == center:
                continue
            sector = slice(min(i, center), max(i, center) + 1)
            # A fin already beside the ball can be moved away from it
            # without treating the starting edge as a new obstruction.
            if wall[center]:
                safe[i] = not inflated[i]
            elif inflated[center]:
                safe[i] = not inflated[i] and not wall[sector].any()
            else:
                safe[i] = not inflated[sector].any()
    return safe


def visible_openings(frame, index):
    """Identify directly supported empty sectors before steering margins."""
    occupied, hazard = frame.profile[index].T
    clearance = occupied if frame.clear_surface is None else frame.clear_surface[index]
    return (clearance <= 0.22) & (hazard <= 0.10) & (frame.confidence[index] >= 0.67)


def bands(frame, index):
    confidence = frame.confidence[index]
    occupied, hazard = frame.profile[index].T
    verified = confidence >= 0.67
    orange = (hazard >= 0.20) & (confidence >= 0.42)
    black = (frame.charcoal[index] >= 0.20) & (occupied >= 0.68) & (hazard <= 0.095) & verified
    clear = visible_openings(frame, index)
    # Aim down the center of a narrow gap between safe sectors. A small
    # miss only bounces. Preserve the wider exclusion next to orange.
    fins = frame.walls[index] > 0 if frame.walls is not None else np.zeros_like(orange)
    walls = padded_wall(fins)
    gap = erode(clear[None, :], 4)[0] & ~pad(orange | fins, 12)
    return gap, erode(black[None, :], 10)[0] & ~walls, orange | walls


def narrow_openings(frame, index):
    """Recover a directly seen gap with charcoal on its non-orange side."""
    occupied, orange_fraction = frame.profile[index].T
    confidence = frame.confidence[index]
    orange = (orange_fraction >= 0.20) & (confidence >= 0.42)
    charcoal = (
        (frame.charcoal[index] >= 0.20)
        & (occupied >= 0.68)
        & (orange_fraction <= 0.095)
        & (confidence >= 0.67)
    )
    clear = visible_openings(frame, index) & (confidence >= 0.82)
    fins = frame.walls[index] > 0 if frame.walls is not None else np.zeros_like(orange)
    candidates = erode(clear[None, :], 4)[0] & pad(orange, 12) & ~pad(orange, 8) & ~pad(fins, 12)
    # A miss toward the opposite edge must land on verified charcoal.
    # Use the smaller orange margin only on the directly visible arc.
    angles = WORLD_ANGLES if len(orange) == WORLD_BINS else ANGLES
    result = np.zeros_like(candidates)
    for i in np.flatnonzero(candidates & (abs(angles) <= 66.0)):
        left = orange[i - 6 : i].any()
        right = orange[i + 1 : i + 7].any()
        if left and not right:
            result[i] = charcoal[i + 3 : i + 11].sum() >= 3
        elif right and not left:
            result[i] = charcoal[i - 10 : i - 2].sum() >= 3
    return result


def available_stroke(angles, pointer, deadline):
    dx = np.rint(-angles / GAIN).astype(int)
    immediate = (pointer + dx >= 8) & (pointer + dx <= 309)
    undo = abs(dx) <= 148
    turn_time = AIM_DEADLINE + stroke_duration(dx) + np.where(immediate, 0.0, REGRIP_SECONDS)
    allowed = undo & ((deadline >= turn_time) | (dx == 0))
    return dx, allowed


def probe_bearing(angles, candidates, gap, unknown, pixels):
    """Choose a sweep toward a known opening or reveal new terrain."""
    targets = angles[gap]
    if len(targets):
        separation = (angles[candidates, None] - targets + 180.0) % 360.0 - 180.0
        progress = abs(targets).min() - abs(separation).min(axis=1)
        if (progress > 0).any():
            return candidates[
                np.argmax(
                    np.where(progress > 0, progress - 0.18 * abs(pixels[candidates]), -np.inf)
                )
            ]
    hidden = angles[unknown]
    relative = (angles[candidates, None] - hidden + 180.0) % 360.0 - 180.0
    gain = (abs(relative) <= 72.0).sum(axis=1) - (abs(hidden) <= 72.0).sum()
    if not (gain > 0).any():
        return None
    return candidates[np.argmax(np.where(gain > 0, gain - 0.18 * abs(pixels[candidates]), -np.inf))]


def extend_probe(flight, frame, ring, origin, pointer):
    """Look farther on the same bounce while keeping a clear way back."""
    if flight is None or frame.ids is None:
        return None
    matching = np.flatnonzero(frame.ids == ring)
    remaining = flight.arrival(ring)
    if len(matching) != 1 or remaining is None or remaining <= 0.36:
        return None
    i = int(matching[0])
    angles = WORLD_ANGLES if frame.profile.shape[1] == WORLD_BINS else ANGLES
    dx, allowed = available_stroke(angles, pointer, remaining)
    home = (pointer - origin) * GAIN
    if abs(home) > 150.0:
        return None
    back = int(np.argmin(abs(angles - home)))
    delay = 0.13
    returning = replace(
        flight,
        level=flight.level + flight.speed * delay + 0.5 * GRAVITY * delay**2,
        speed=flight.speed + GRAVITY * delay,
    )
    return_clear = wall_sweep_clear(frame, returning)
    if not return_clear[back]:
        return None
    gap, black, orange = bands(frame, i)
    hazard = scout_landing_hazards(frame, i, orange)
    forward = (
        (dx * (pointer - origin) > 0)
        & (abs(angles) >= 22.0)
        & (abs(angles) <= 56.0)
        & (abs(pointer + dx - origin) <= 148)
        & (pointer + dx >= 8)
        & (pointer + dx <= 309)
    )
    safe = allowed & wall_sweep_clear(frame, flight) & return_clear
    candidates = np.flatnonzero(forward & safe & (frame.confidence[i] >= 0.67))
    if not len(candidates):
        return None
    unknown = (frame.confidence[i] < 0.67) & ~hazard
    end = probe_bearing(angles, candidates, gap, unknown, dx)
    if end is None:
        return None
    return Turn(
        ring,
        "probe_extend",
        int(dx[end]),
        remaining,
        0.0,
        False,
        (int(gap.sum()), int(black.sum())),
        not safe.all(),
    )


def choose(
    flight,
    frame,
    pointer,
    allow_scout=False,
    scout_direction=-1,
    may_reverse=True,
    visited_angles=(),
    allow_narrow=False,
    confirmed_ring=None,
):
    if flight is None or frame.ids is None:
        return None
    if flight.speed > 1.5 and 0.015 < flight.level - floor(flight.level) < LAYER_CLEARANCE:
        # Finish the current ring before rotating a solid sector into the ball.
        return None
    ring = ceil(flight.level - BASE_CONTACT - (0.065 if flight.speed < 0 else 0.0))
    indices = np.flatnonzero(frame.ids == ring)
    if len(indices) != 1:
        return None
    impact = flight.arrival(ring)
    if impact is None or impact > 1.05:
        return None
    i = int(indices[0])
    gap, black, orange = bands(frame, i)
    narrow = narrow_openings(frame, i) & ~gap if allow_narrow else np.zeros_like(gap)
    gap |= narrow
    angles = WORLD_ANGLES if len(gap) == WORLD_BINS else ANGLES
    center = len(angles) // 2
    if confirmed_ring == ring and not orange[center] and not gap[center]:
        black[center] = True
    if not (gap.any() or black.any() or orange.any()):
        return None
    occupied, hazard = frame.profile[i].T
    clearance = occupied if frame.clear_surface is None else frame.clear_surface[i]
    flat_orange = (hazard >= 0.20) & (frame.confidence[i] >= 0.42)
    center_open = bool(
        clearance[center] <= 0.22 and hazard[center] <= 0.10 and frame.confidence[i, center] >= 0.67
    )
    dx, available = available_stroke(angles, pointer, impact)
    sweep = wall_sweep_clear(frame, flight)
    allowed = available & sweep & (abs(angles) <= 88.0)
    preference = np.full(len(angles), -5.0)
    preference[gap] = 1.0
    preference[black] = 0.09
    braking_available = bool((black & allowed).any())
    # If a gap is followed by verified charcoal, it is safe to take the drop.
    # If the next ring is orange at the same bearing, allow the gap only
    # where there is enough flight left for an independently verified turn.
    following = np.flatnonzero(frame.ids == ring + 1)
    further = np.flatnonzero(frame.ids == ring + 2)
    drop_boxed = False
    drop_hazards = np.zeros_like(gap)
    if len(following) == 1:
        j = int(following[0])
        g2, b2, r2 = bands(frame, j)
        next_impact = flight.arrival(ring + 1)
        clear_time = flight.arrival(ring + LAYER_CLEARANCE)
        time_to_switch = (
            next_impact - clear_time if next_impact is not None and clear_time is not None else 0.0
        )
        preference[gap & b2] += 0.48
        preference[gap & g2] += 0.77
        preference[gap & r2] = -0.65
        boxed = boxed_landings(frame, j, b2, r2)
        drop_hazards |= r2
        drop_boxed = bool(boxed[center])
        preference[gap & boxed] = -0.4 if braking_available else 0.12
        exits = g2 | (b2 & ~boxed)
        # A landing that is still hidden needs time for an independently
        # verified correction after the ball clears this platform.
        unknown = np.flatnonzero(gap & ~(g2 | b2 | r2))
        preference[unknown] = -0.35 if braking_available else 0.65
        if time_to_switch >= AIM_DEADLINE and exits.any() and unknown.size:
            next_angles = (angles[exits] - angles[unknown, None] + 180.0) % 360.0 - 180.0
            next_dx = np.rint(-next_angles / GAIN).astype(int)
            after_first = (
                np.where(
                    (pointer + dx[unknown] >= 8) & (pointer + dx[unknown] <= 309), pointer, 159
                )
                + dx[unknown]
            )
            next_pointer = after_first[:, None] + next_dx
            regrip = (next_pointer < 8) | (next_pointer > 309)
            needed = AIM_DEADLINE + stroke_duration(next_dx) + REGRIP_SECONDS * regrip
            reachable = ((abs(next_angles) <= 88.0) & (needed <= time_to_switch)).any(axis=1)
            preference[unknown[reachable]] = 1.07
        if len(further) == 1:
            k = int(further[0])
            g3, b3, r3 = bands(frame, k)
            drop_hazards |= g2 & r3
            preference[gap & g2 & b3] += 0.33
            preference[gap & g2 & g3] += 0.51
            if braking_available:
                preference[gap & g2 & r3] = -0.35
            else:
                preference[gap & g2 & r3] -= 0.4
    drop_hazard = bool(drop_hazards[center])
    drop_blocked = drop_hazard or drop_boxed
    preference[~allowed] = -10.0
    # More clearance is useful within the same opening. Keeping a centered
    # gap avoids unnecessary changes while a rapid drop is under way.
    distance = np.arange(len(angles))
    for choices in (gap, black):
        walls = np.flatnonzero(~choices)
        if len(walls):
            clearance = np.min(abs(distance[:, None] - walls), axis=1)
            preference[choices] += np.minimum(clearance[choices], 9) * 0.009
    preference -= abs(dx) * 0.0023
    if allowed[center] and preference[center] > 0:
        preference[center] += 0.14
    pick = int(np.argmax(preference))
    if black[center] and black[pick]:
        pick = center
    active_orange = bool(
        orange[center - 2 : center + 3].any() or flat_orange[center - 4 : center + 5].any()
    )
    secure_origin = black[center] and bool(visited_angles)
    if (
        allow_scout
        and (not active_orange or secure_origin)
        and flight.speed < -0.6
        and impact > 0.36
        and flight.level < ring - 0.24
        and not np.any(gap & (preference > 0.52))
    ):
        # A full front view can still hide the ring's only opening on the back.
        # Advance the scouting direction between bounces, leaving time to turn
        # again once the next part of the ring is visible.
        orange_landing = scout_landing_hazards(frame, i, orange)
        scout_landings = black | (gap & ~drop_hazards)
        fresh = np.ones(len(angles), bool)
        distant_gaps = angles[gap & (abs(angles) > 88.0)]
        if distant_gaps.size:
            target = distant_gaps[np.argmin(abs(distant_gaps))]
            scout_direction = -1 if target > 0 else 1
        if visited_angles:
            distance = (angles[:, None] - visited_angles + 180.0) % 360.0 - 180.0
            fresh = (abs(distance) >= 16.0).all(axis=1)
            # On a stalled layer, aim at the nearest verified landing that
            # exposes a new view. The flight and wall limits still apply.
            recovery = np.flatnonzero(fresh & allowed & ~orange_landing & scout_landings)
            if len(recovery):
                # Prefer a waypoint toward a mapped opening, or the one
                # that brings the most unobserved sectors into view.
                if distant_gaps.size:
                    remaining = (angles[recovery, None] - distant_gaps + 180.0) % 360.0 - 180.0
                    value = -abs(remaining).min(axis=1)
                else:
                    unknown = (frame.confidence[i] < 0.67) & ~orange_landing
                    relative = (angles[recovery, None] - angles[unknown] + 180.0) % 360.0 - 180.0
                    value = (abs(relative) <= 72.0).sum(axis=1)
                end = recovery[np.argmax(value - 0.18 * abs(dx[recovery]))]
                return Turn(
                    ring,
                    "recovery",
                    int(dx[end]),
                    impact,
                    0.0,
                    active_orange,
                    (int(gap.sum()), int(black.sum())),
                    not sweep.all(),
                    drop_blocked,
                    center_open,
                    drop_hazard=drop_hazard,
                )
        steps = (scout_direction, -scout_direction) if may_reverse else (scout_direction,)
        for pixels in (SCOUT_PIXELS * direction for direction in steps):
            end = int(np.argmin(abs(angles + pixels * GAIN)))
            if (
                not active_orange
                and fresh[end]
                and allowed[end]
                and not orange_landing[end]
                and scout_landings[end]
            ):
                return Turn(
                    ring,
                    "scout",
                    pixels,
                    impact,
                    0.0,
                    active_orange,
                    (int(gap.sum()), int(black.sum())),
                    not sweep.all(),
                    drop_blocked,
                    center_open,
                    drop_hazard=drop_hazard,
                )
        if visited_angles and black[center] and impact > 0.48:
            # A flat orange sector is safe to look past on the way up.
            # Reserve time and pointer travel to undo the turn on the
            # first settled frame if it does not reveal a landing.
            return_delay = 0.13
            returning = replace(
                flight,
                level=flight.level + flight.speed * return_delay + 0.5 * GRAVITY * return_delay**2,
                speed=flight.speed + GRAVITY * return_delay,
            )
            can_return = wall_sweep_clear(frame, returning)
            candidate = (
                fresh & allowed & can_return & (abs(angles) >= 32.0) & (frame.confidence[i] >= 0.67)
            )
            probes = np.flatnonzero(candidate)
            if len(probes):
                unknown = (frame.confidence[i] < 0.67) & ~orange_landing
                end = probe_bearing(angles, probes, gap, unknown, dx)
                if end is not None:
                    return Turn(
                        ring,
                        "probe",
                        int(dx[end]),
                        impact,
                        0.0,
                        active_orange,
                        (int(gap.sum()), int(black.sum())),
                        not sweep.all(),
                        drop_blocked,
                        center_open,
                        drop_hazard=drop_hazard,
                    )
    if preference[pick] < 0.0:
        if not braking_available:
            return Turn(
                ring,
                "unknown",
                0,
                impact,
                float(preference[pick]),
                active_orange,
                (int(gap.sum()), int(black.sum())),
                not sweep.all(),
                drop_blocked,
                center_open,
                drop_hazard=drop_hazard,
            )
        # A long stroke can rank below zero even when its landing is safe.
        # Use the highest-ranked reachable charcoal sector as a fallback.
        pick = int(np.argmax(np.where(black & allowed, preference, -np.inf)))
    return Turn(
        ring,
        "gap" if gap[pick] else "black",
        int(dx[pick]),
        impact,
        float(preference[pick]),
        active_orange,
        (int(gap.sum()), int(black.sum())),
        not sweep.all(),
        drop_blocked,
        center_open,
        bool(narrow[pick]),
        drop_hazard,
    )


def finish_stall_stroke(flight, frame):
    """Aim an already qualified run at a clearly visible flat danger sector."""
    if flight is None or frame.ids is None or not 0 < flight.speed < 4.8:
        return None
    ring = ceil(flight.level - BASE_CONTACT)
    matching = np.flatnonzero(frame.ids == ring)
    if len(matching) != 1:
        return None
    impact = flight.arrival(ring)
    if impact is None or not 0.105 < impact < 0.34:
        return None
    index = int(matching[0])
    angles = WORLD_ANGLES if frame.profile.shape[1] == WORLD_BINS else ANGLES
    orange = (frame.profile[index, :, 1] >= 0.65) & (frame.confidence[index] >= 0.80)
    core = erode(orange[None, :], 8)[0]
    options = np.flatnonzero(core & (np.abs(angles) <= 62.0) & (np.abs(angles) >= 8.0))
    if not len(options):
        return None
    nearest = int(options[np.argmin(np.abs(angles[options]))])
    pixels = round(-angles[nearest] / GAIN)
    return pixels if impact >= AIM_DEADLINE + stroke_duration(pixels) else None
