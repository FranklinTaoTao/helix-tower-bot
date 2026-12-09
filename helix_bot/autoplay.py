"""Play successive rounds and log scores and controller decisions."""

import json
import signal
import time
from argparse import ArgumentParser
from collections import deque
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .flight import STALL_SECONDS, FlightTracker, LandingEvidence, LayerDwell
from .policy import (
    FRAME_INTERVAL,
    GAIN,
    REGRIP_SECONDS,
    VISIBLE_DELAY,
    choose,
    extend_probe,
    finish_stall_stroke,
    stroke_positions,
)
from .score import HelixScore, ScoreLatch
from .tower import RingMemory, TowerVision, angular_match
from .ui import HelixScreen
from .walls import WallMemory
from .x11 import HelixWindow

RECOVERY_AFTER = 1.5


def hold_landing(commitment, choice, stamp):
    if commitment is None or not choice.pixels or choice.center_red:
        return False
    ring, deadline, kind = commitment
    if choice.ring != ring or stamp >= deadline:
        return False
    if kind == "gap":
        # A boxed black landing still supports this drop. Keep the gap
        # commitment unless the updated forecast shows an actual hazard.
        return choice.kind != "gap" and not choice.drop_hazard
    return choice.kind == "black" and not (choice.center_open and choice.drop_blocked)


def run(
    folder,
    limit,
    max_rounds,
    resume_score=None,
    exclude_current=False,
    stalled_finish=None,
    resumed_idle=0.0,
    target_score=200,
    required_streak=10,
    abandon_stalled=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    campaign = folder / "scores.jsonl"
    past = (
        [json.loads(line) for line in campaign.read_text().splitlines()]
        if campaign.exists()
        else []
    )
    streak = 0
    for row in reversed(past):
        if row.get("interrupted"):
            continue
        if row["score"] < target_score:
            break
        streak += 1
    if streak >= required_streak:
        print(f"Streak already verified at {streak}/{required_streak}", flush=True)
        return
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    vision = TowerVision(full_circle=True)
    ring_memory = RingMemory()
    wall_memory = WallMemory()
    flight = FlightTracker()
    dwell = LayerDwell()
    landing_evidence = LandingEvidence()
    scores = HelixScore()
    ui = HelixScreen()
    game = HelixWindow()
    game.focus()
    start = next_frame = time.monotonic()
    restart_sent = False
    pending_start = None
    score = ScoreLatch()
    armed = False
    excluded = False
    stage_begin = start
    last_progress = start
    finish_sent = None
    finish_reason = None
    cursor = 159
    soft_wait = 0.0
    yaw = 0.0
    pending_yaw = None
    stroke_reference = None
    settled_reference = None
    stroke_path = deque()
    stroke_start = 0.0
    rounds = 0
    cleanup_deadline = None
    frames = 0
    idle_since = start
    scout_steps = 0
    scout_direction = -1
    scout_headings = deque()
    committed_landing = None
    probe_home = None
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    max_observed = 0

    def log(out, stamp, **data):
        out.write(json.dumps({"t": round(stamp - start, 6), **data}) + "\n")

    def drag_to(pointer_target):
        nonlocal cursor, pending_yaw, soft_wait, stroke_start, stroke_reference
        path = stroke_positions(cursor, pointer_target)
        if not game.move_pointer(path[0], 418):
            return None
        stroke_start = time.monotonic()
        stroke_path.extend(path[1:])
        visible_at = stroke_start + (len(path) - 1) * FRAME_INTERVAL + VISIBLE_DELAY
        pending_yaw = (visible_at, (pointer_target - cursor) * GAIN)
        stroke_reference = raw_frame if len(path) == 4 else None
        soft_wait = visible_at + 0.005
        cursor = pointer_target
        return path

    def end_drag():
        nonlocal pending_yaw, stroke_reference, settled_reference
        game.end_drag()
        settled_reference = None
        if stroke_path:
            stroke_path.clear()
            pending_yaw = None
            stroke_reference = None
            ring_memory.reset()
            wall_memory.reset()

    try:
        with (
            (folder / f"{run_id}-trace.jsonl").open("x", buffering=1) as trace,
            campaign.open("a", buffering=1) as results,
        ):
            while not stop and time.monotonic() - start < limit and not game.stopped():
                now = time.monotonic()
                if now < next_frame:
                    time.sleep(next_frame - now)
                next_frame = max(next_frame + FRAME_INTERVAL, time.monotonic())
                if not game.focused():
                    if time.monotonic() - start > 2.0:
                        log(trace, time.monotonic(), event="focus_lost", score=score.score)
                        break
                    continue
                if game.pointer_displaced():
                    log(trace, time.monotonic(), event="pointer_taken_over", score=score.score)
                    break
                before = time.monotonic()
                image = game.capture()
                captured = time.monotonic()
                stamp = (before + captured) / 2
                frames += 1
                if cleanup_deadline is not None:
                    action = ui.inspect(image, allow_restart=True)
                    board_visible = action is not None and action.kind == "restart"
                    if stamp >= cleanup_deadline or board_visible:
                        log(trace, stamp, event="batch_finished", rounds=rounds, streak=streak)
                        break
                    if action and ui.ready(action, stamp) and game.click_at(action.x, action.y):
                        ui.clicked(stamp)
                        log(
                            trace,
                            stamp,
                            event="ui",
                            action=action.kind,
                            confidence=round(action.confidence, 3),
                        )
                    continue
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                raw_frame = frame = vision.observe(image, hsv)
                if pending_yaw and not stroke_path and stamp >= pending_yaw[0]:
                    rotation = pending_yaw[1]
                    if stroke_reference is not None and frame.ids is not None:
                        match = angular_match(
                            stroke_reference, frame, max_degrees=12.0, step=2.0, expected=rotation
                        )
                        if match and match[1] <= 0.065 and match[2] >= 0.004 and match[3] >= 60.0:
                            log(
                                trace,
                                stamp,
                                event="yaw_observed",
                                score=score.score,
                                expected=round(rotation, 2),
                                observed=round(match[0], 2),
                            )
                            rotation = match[0]
                    yaw += rotation
                    pending_yaw = None
                    stroke_reference = None
                    settled_reference = frame
                elif (
                    pending_yaw is None
                    and committed_landing
                    and frame.ids is not None
                    and frames % 2 == 0
                ):
                    if settled_reference is None:
                        settled_reference = frame
                    else:
                        previous = settled_reference.ball_level
                        current = frame.ball_level
                        if (
                            not np.isfinite(previous)
                            or not np.isfinite(current)
                            or abs(current - previous) > 0.7
                        ):
                            settled_reference = frame
                        else:
                            drift = angular_match(
                                settled_reference, frame, max_degrees=18.0, step=2.0
                            )
                            if (
                                drift
                                and abs(drift[0]) >= 4.0
                                and drift[1] <= 0.038
                                and drift[2] >= 0.006
                                and drift[3] >= 60.0
                            ):
                                yaw += drift[0]
                                settled_reference = frame
                                committed_landing = None
                                log(
                                    trace,
                                    stamp,
                                    event="rotation_after_stroke",
                                    score=score.score,
                                    degrees=round(drift[0], 2),
                                )
                # While a stroke is in flight the visible yaw is ambiguous.
                # Resume registering walls after the measured delivery window.
                if pending_yaw is None and frame.ids is not None:
                    walls = wall_memory.update(frame.ids, frame.walls, stamp, yaw)
                    frame = ring_memory.update(replace(frame, walls=walls), stamp, yaw)
                motion = flight.update(stamp, frame)
                action = (
                    ui.inspect(image, allow_restart=True)
                    if not frame.active or frame.ball is None
                    else None
                )

                if stroke_path and frame.active and action is None:
                    if not game.move_pointer(stroke_path[0], 418):
                        log(trace, stamp, event="stroke_interrupted", score=score.score)
                        break
                    stroke_path.popleft()
                    if not stroke_path:
                        dispatched = time.monotonic()
                        pending_yaw = (dispatched + VISIBLE_DELAY, pending_yaw[1])
                        soft_wait = pending_yaw[0] + 0.005
                        log(
                            trace,
                            dispatched,
                            event="stroke_done",
                            score=score.score,
                            x=cursor,
                            motion_ms=round((dispatched - stroke_start) * 1000, 2),
                        )

                if armed and action is not None:
                    end_drag()
                    if action.kind in ("skip_continue", "skip_coins", "restart"):
                        peak = score.score
                        if excluded:
                            log(trace, stamp, event="excluded_round_end", score=peak, streak=streak)
                            print(
                                f"Interruption excluded. Result {peak}. Streak {streak}/{required_streak}.",
                                flush=True,
                            )
                        else:
                            rounds += 1
                            streak = streak + 1 if peak >= target_score else 0
                            row = {
                                "session": run_id,
                                "round": len(past) + rounds,
                                "score": peak,
                                "target": target_score,
                                "streak": streak,
                                "duration": round(stamp - stage_begin, 3),
                            }
                            if finish_sent is not None and stamp - finish_sent < 2.5:
                                row["finish"] = finish_reason
                            results.write(json.dumps(row) + "\n")
                            print(
                                f"Round {row['round']}: {peak}. Streak {streak}/{required_streak}.",
                                flush=True,
                            )
                            log(trace, stamp, event="round_end", **row)
                        armed = False
                        excluded = False
                        pending_start = None
                        if streak >= required_streak or rounds >= max_rounds:
                            cleanup_deadline = stamp + 11.0
                            continue
                    elif action.kind in (
                        "close_ad",
                        "close_gift",
                        "close_daily_reward",
                        "close_skin",
                    ):
                        # Preserve the score if an interstitial covers a live round.
                        soft_wait = stamp + 0.06

                if action is not None:
                    idle_since = stamp
                    if ui.ready(action, stamp) and game.click_at(action.x, action.y):
                        ui.clicked(stamp)
                        log(
                            trace,
                            stamp,
                            event="ui",
                            action=action.kind,
                            confidence=round(action.confidence, 3),
                        )
                        if action.kind == "restart":
                            exclude_current = False
                            restart_sent = True
                            pending_start = stamp
                            max_observed = 0
                            score = ScoreLatch()
                            vision.reset()
                            ring_memory.reset()
                            wall_memory.reset()
                            yaw = 0.0
                            pending_yaw = None
                            stroke_reference = None
                            flight.samples.clear()
                    continue

                if not frame.active:
                    end_drag()
                    ring_memory.reset()
                    wall_memory.reset()
                    landing_evidence.reset()
                    if stamp - idle_since > 12.0:
                        log(trace, stamp, event="unrecognized_screen", score=score.score)
                        print("Unrecognized screen or transition. Pausing input.", flush=True)
                        break
                    continue
                idle_since = stamp
                read = scores.read(hsv)
                if not armed:
                    # A stopped process can reattach to the same marked run.
                    # The live score must agree with the most recent reading.
                    want = (
                        read if exclude_current else (0 if resume_score is None else resume_score)
                    )
                    if frame.ball is None or want is None or read != want:
                        continue
                    armed = True
                    excluded = exclude_current and want > 0
                    exclude_current = False
                    stage_begin = pending_start if pending_start is not None else stamp
                    last_progress = stamp - (resumed_idle if resume_score is not None else 0.0)
                    score = ScoreLatch()
                    score.score = want
                    dwell.reset(resumed_idle if resume_score is not None else 0.0)
                    landing_evidence.reset()
                    finish_sent = None
                    max_observed = want
                    cursor = 159
                    soft_wait = stamp
                    scout_steps = 0
                    scout_direction = -1
                    scout_headings.clear()
                    committed_landing = None
                    probe_home = None
                    event = (
                        "excluded_round_resume"
                        if excluded
                        else ("round_start" if resume_score is None else "round_resume")
                    )
                    log(
                        trace,
                        stamp,
                        event=event,
                        round=len(past) + rounds + 1,
                        from_restart=restart_sent,
                        score=want,
                    )
                    resume_score = None
                if score.observe(read):
                    last_progress = stamp
                    finish_sent = None
                    if score.score >= target_score and max_observed < target_score and not excluded:
                        print(f"Round {len(past) + rounds + 1} reached {target_score}.", flush=True)
                    max_observed = score.score
                    log(trace, stamp, event="score", score=score.score)
                ball_level = frame.ball_level
                layer_seconds, new_stall = dwell.observe(stamp, ball_level)
                settled = (
                    not stroke_path
                    and pending_yaw is None
                    and stamp >= soft_wait
                    and np.isfinite(ball_level)
                )
                known_landing, bounced = landing_evidence.observe(
                    motion, dwell.ring, yaw, stamp, settled
                )
                confirmed_ring = dwell.ring if known_landing else None
                if bounced:
                    log(
                        trace,
                        stamp,
                        event="bounce_confirmed",
                        score=score.score,
                        ring=dwell.ring,
                        yaw=round(yaw, 2),
                    )
                if new_stall:
                    log(
                        trace,
                        stamp,
                        event="layer_stall",
                        score=score.score,
                        ring=dwell.ring,
                        seconds=round(layer_seconds, 2),
                    )
                    print(f"Stall on ring {dwell.ring} at {score.score} points.", flush=True)
                if np.isfinite(ball_level):
                    if layer_seconds < RECOVERY_AFTER:
                        scout_headings.clear()
                    else:
                        # Revisit a sector once the terrain observation
                        # from that turn has expired from the map.
                        while scout_headings and stamp - scout_headings[0][0] > ring_memory.hold:
                            scout_headings.popleft()
                        if not scout_headings:
                            scout_headings.append((stamp, yaw))
                after_probe = None
                allow_narrow = layer_seconds >= STALL_SECONDS
                if probe_home and not stroke_path and stamp >= soft_wait:
                    origin, ring, extended = probe_home
                    after_probe = choose(
                        motion,
                        frame,
                        cursor,
                        allow_narrow=allow_narrow,
                        confirmed_ring=confirmed_ring,
                    )
                    # The planner includes regrip time in reachability.
                    # The normal dispatch path can recenter the pointer.
                    landing = (
                        after_probe
                        and after_probe.ring == ring
                        and after_probe.kind in ("black", "gap")
                    )
                    farther = None
                    if not extended and (
                        not landing
                        or (
                            after_probe.kind == "black"
                            and abs(cursor + after_probe.pixels - origin) < 12
                        )
                    ):
                        farther = extend_probe(motion, frame, ring, origin, cursor)
                    if farther:
                        after_probe = farther
                    elif landing:
                        probe_home = None
                        log(
                            trace,
                            stamp,
                            event="probe_found_landing",
                            score=score.score,
                            ring=ring,
                            landing=after_probe.kind,
                            pixels=after_probe.pixels,
                        )
                    else:
                        return_pixels = origin - cursor
                        path = drag_to(origin)
                        if path:
                            log(
                                trace,
                                stamp,
                                event="probe_return",
                                score=score.score,
                                ring=ring,
                                pixels=return_pixels,
                                path=path,
                                observed_choice=asdict(after_probe) if after_probe else None,
                            )
                            probe_home = None
                        continue
                if frame.ball is None or stroke_path or stamp < soft_wait:
                    continue
                if finish_sent is not None and stamp - finish_sent < 2.0:
                    continue

                if not game.dragging:
                    cursor = 159
                    if game.begin_drag(cursor, 418):
                        soft_wait = stamp + REGRIP_SECONDS
                        log(trace, stamp, event="regrip", x=cursor)
                    continue
                qualified = (
                    read is not None and read >= target_score and score.score >= target_score
                )
                finish_after = stalled_finish if qualified else abandon_stalled
                stalled_for = min(layer_seconds, stamp - last_progress)
                if (
                    finish_after is not None
                    and not excluded
                    and read == score.score
                    and stalled_for >= finish_after
                ):
                    stroke = finish_stall_stroke(motion, frame)
                    if stroke is not None:
                        pointer_target = cursor + stroke
                        if not 8 <= pointer_target <= 309:
                            end_drag()
                            cursor = 159
                            if game.begin_drag(cursor, 418):
                                soft_wait = stamp + REGRIP_SECONDS
                            continue
                        path = drag_to(pointer_target)
                        if path:
                            finish_sent = stroke_start
                            finish_reason = (
                                "deliberate qualified stall finish"
                                if qualified
                                else "abandoned persistent stall"
                            )
                            idle = round(stalled_for, 2)
                            action = "qualified_stall_finish" if qualified else "abandoned_stall"
                            log(
                                trace,
                                stamp,
                                event=action,
                                score=score.score,
                                ring=dwell.ring,
                                pixels=stroke,
                                idle=idle,
                                path=path,
                            )
                            print(
                                f"{finish_reason.capitalize()} at {score.score} after {idle:.0f}s.",
                                flush=True,
                            )
                            continue
                if motion is not None and motion.speed > 0.6:
                    scout_steps = 0
                choice = after_probe or choose(
                    motion,
                    frame,
                    cursor,
                    allow_scout=scout_steps < 4,
                    scout_direction=scout_direction,
                    may_reverse=scout_steps == 0,
                    visited_angles=tuple(yaw - heading for _, heading in scout_headings),
                    allow_narrow=allow_narrow,
                    confirmed_ring=confirmed_ring,
                )
                if choice is None:
                    continue
                if hold_landing(committed_landing, choice, stamp):
                    if frames % 3 == 0:
                        log(
                            trace,
                            stamp,
                            event="hold_landing",
                            score=score.score,
                            ring=choice.ring,
                            pixels=choice.pixels,
                            landing=committed_landing[2],
                        )
                    continue
                if choice.kind == "gap" and not choice.pixels:
                    committed_landing = (choice.ring, stamp + choice.deadline, "gap")
                if choice.pixels:
                    pointer_target = cursor + choice.pixels
                    if not 8 <= pointer_target <= 309:
                        end_drag()
                        cursor = 159
                        if game.begin_drag(cursor, 418):
                            soft_wait = stamp + REGRIP_SECONDS
                            log(trace, stamp, event="regrip", x=cursor, ring=choice.ring)
                        continue
                    origin = cursor
                    path = drag_to(pointer_target)
                    if path:
                        if choice.kind == "probe":
                            probe_home = (origin, choice.ring, False)
                        elif choice.kind == "probe_extend":
                            probe_home = (probe_home[0], choice.ring, True)
                        log(
                            trace,
                            stamp,
                            event="turn",
                            score=score.score,
                            x=cursor,
                            flight=asdict(motion),
                            decision=asdict(choice),
                            path=path,
                            dispatch_ms=round((stroke_start - stamp) * 1000, 3),
                        )
                        if choice.kind in ("black", "recovery", "gap"):
                            committed_landing = (choice.ring, stamp + choice.deadline, choice.kind)
                        else:
                            committed_landing = None
                        if choice.kind in ("scout", "recovery", "probe", "probe_extend"):
                            scout_steps += 1
                            scout_direction = 1 if choice.pixels > 0 else -1
                            if scout_headings:
                                scout_headings.append((stamp, pending_yaw[1] + yaw))
                elif frames % 3 == 0:
                    log(
                        trace,
                        stamp,
                        event="coast",
                        score=score.score,
                        flight=asdict(motion),
                        decision=asdict(choice),
                    )
                if frames % 30 == 0:
                    log(
                        trace,
                        stamp,
                        event="timing",
                        pipeline_ms=round((time.monotonic() - stamp) * 1000, 3),
                    )
            log(
                trace,
                time.monotonic(),
                event="stop",
                armed=armed,
                excluded=excluded,
                score=score.score,
                streak=streak,
                frames=frames,
            )
    finally:
        game.close()


def main():
    cv2.setNumThreads(1)
    parser = ArgumentParser(
        description=__doc__, epilog="Press F8 or move the mouse to the upper-left corner to stop."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs"), help="Directory for local JSONL logs"
    )
    parser.add_argument(
        "--duration", type=float, default=900.0, help="Maximum session time in seconds"
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--target", type=int, default=1000, help="Score required to qualify")
    parser.add_argument(
        "--streak", type=int, default=1, help="Number of consecutive qualifying results"
    )
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument(
        "--resume-score", type=int, help="Resume the current round at its last verified live score"
    )
    continuation.add_argument(
        "--exclude-current",
        action="store_true",
        help="Play out the interrupted round outside the score streak",
    )
    parser.add_argument(
        "--finish-stalled-after",
        type=float,
        help="End an already-qualified run after this many seconds on one layer",
    )
    parser.add_argument(
        "--abandon-stalled-after",
        type=float,
        help="End an unqualified run after this many seconds on one layer",
    )
    parser.add_argument(
        "--resume-idle",
        type=float,
        default=0.0,
        help="Previously verified time on the same layer of the resumed round",
    )
    options = parser.parse_args()
    if min(options.target, options.streak, options.rounds) < 1:
        parser.error("target, streak, and rounds must be positive")
    run(
        options.output,
        options.duration,
        options.rounds,
        options.resume_score,
        options.exclude_current,
        options.finish_stalled_after,
        options.resume_idle,
        options.target,
        options.streak,
        options.abandon_stalled_after,
    )


if __name__ == "__main__":
    main()
