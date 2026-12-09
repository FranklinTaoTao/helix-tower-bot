"""Predict the next ring crossing and which visible gaps can be rolled into it."""

from collections import deque
from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

GRAVITY = 9.8  # ring spacings per second squared
BASE_CONTACT = 0.015
LAYER_CLEARANCE = 0.19
STALL_SECONDS = 10.0


@dataclass(frozen=True)
class Flight:
    level: float
    speed: float
    rms: float

    def arrival(self, ring):
        velocity = self.speed
        target = ring + BASE_CONTACT
        discriminant = velocity**2 + 2 * GRAVITY * (target - self.level)
        if discriminant < 0:
            return None
        value = (sqrt(discriminant) - velocity) / GRAVITY
        return value if value > 0.0 else None


def flight_fit(times, levels):
    """Fit velocity with fixed gravity in camera-compensated ring units."""
    time = np.asarray(times, dtype=float)
    level = np.asarray(levels, dtype=float)
    ts = time - time[-1]
    for window in (0.175, 0.112, 0.084):
        valid = np.isfinite(level) & (ts >= -window)
        if valid.sum() < 5 or np.ptp(ts[valid]) < 0.062:
            continue
        x = ts[valid]
        samples = level[valid] - 0.5 * GRAVITY * x * x
        centered = x - x.mean()
        speed = centered @ (samples - samples.mean()) / (centered @ centered)
        origin = samples.mean() - speed * x.mean()
        error = np.sqrt(np.mean((origin + speed * x - samples) ** 2))
        if error <= 0.039 and abs(speed) < 21 and (abs(origin - level[-1]) <= 0.06):
            return Flight(float(origin), float(speed), float(error))
    return None


class FlightTracker:
    def __init__(self):
        self.samples = deque(maxlen=16)

    def update(self, stamp, frame):
        if not frame.active:
            self.samples.clear()
            return None
        z = frame.ball_level
        if not np.isfinite(z):
            return None
        if self.samples and stamp - self.samples[-1][0] > 0.077:
            self.samples.clear()
        self.samples.append((stamp, z))
        x, y = zip(*self.samples)
        return flight_fit(x, y)


class LayerDwell:
    """Measure continuous tracking on a layer and flag its first stall."""

    def __init__(self):
        self.reset()

    def reset(self, elapsed=0.0):
        self.ring = None
        self.since = None
        self.last_seen = None
        self.resumed_elapsed = elapsed
        self.reported = False

    def observe(self, stamp, level):
        if not np.isfinite(level):
            return 0.0, False
        # Briefly overshooting the contact plane is part of a bounce.
        # Require the same clearance as the planner before advancing a ring.
        ring = ceil(level - LAYER_CLEARANCE)
        if self.ring != ring or stamp - self.last_seen > 0.5:
            self.ring = ring
            self.since = stamp - self.resumed_elapsed
            self.resumed_elapsed = 0.0
            self.reported = False
        self.last_seen = stamp
        elapsed = stamp - self.since
        new_stall = elapsed >= STALL_SECONDS and not self.reported
        self.reported |= new_stall
        return elapsed, new_stall


class LandingEvidence:
    """Remember a physically confirmed bounce at one ring and bearing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.approach = None
        self.landing = None

    def observe(self, flight, ring, yaw, stamp, settled):
        confirmed = False
        if not settled or ring is None:
            self.approach = None
        elif flight is not None:
            if flight.speed >= 1.6 and flight.level > ring - 0.28:
                self.approach = (ring, yaw, stamp)
            elif flight.speed < -1.2 and self.approach:
                old_ring, old_yaw, previous = self.approach
                if (
                    ring == old_ring
                    and stamp - previous <= 0.15
                    and flight.level > ring - 0.48
                    and abs(yaw - old_yaw) <= 1.0
                ):
                    self.landing = (ring, yaw)
                    confirmed = True
                self.approach = None
        if not settled or self.landing is None or self.landing[0] != ring:
            return False, confirmed
        difference = (yaw - self.landing[1] + 180.0) % 360.0 - 180.0
        return abs(difference) <= 2.5, confirmed
