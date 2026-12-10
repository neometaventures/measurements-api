"""Body measurements from MediaPipe pose landmarks and a body segmentation mask.

The front photo gives widths, the side photo gives depths, and each
circumference is the ellipse through a width and a depth. Everything is
scaled from the person's outline (top of head to ankle bones) against the
height they enter. `web/measure.js` is a line-for-line port of this file:
keep the two in step.

Inputs per photo: `landmarks`, a (33, 4) array of normalized x, y, z,
visibility, and `mask`, a (height, width) bool array of person pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

NOSE, MOUTH_LEFT, MOUTH_RIGHT = 0, 9, 10
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

VISIBLE = 0.5

# Constants below marked ANSUR II come from the 4,082 men of the 2012 US Army
# anthropometric survey (public data, Gordon et al., NATICK/TR-15/007).
#
# Depth / width of each cross-section: (fallback without a side photo, min, max):
# the ANSUR II median and its 1st and 99th percentiles. A side-photo depth
# outside the range is clamped rather than trusted.
DEPTH_RATIO = {
    "chest": (0.69, 0.58, 0.80),
    "waist": (0.72, 0.62, 0.88),
    "hip": (0.71, 0.60, 0.83),
}
# Torso cross-sections are boxier than ellipses: a tape around them is this
# many times the ellipse through the same breadth and depth. Waist and hip are
# ANSUR II medians (without them the ellipse reads 5% and 8% short). ANSUR's
# chest breadth is taken with the caliper pressed onto the rib cage, about 8 cm
# narrower than an outline, so it can't calibrate the chest: the chest uses the
# mean of the other two, and its depth ratios above are for an outline breadth
# that, with this factor, reproduces each man's chest circumference.
SHAPE_FACTOR = {"chest": 1.072, "waist": 1.054, "hip": 1.089}
# Shoulder (acromion) breadth as a share of the breadth across the deltoids,
# which is what the outline's outer edges are (ANSUR II median). A sleeve
# starts at the acromion.
ACROMION_SHARE = 0.815

# Roughly half an upper arm's thickness: an arm whose centre line is further
# than this from the torso's centre line in the side photo is held in front.
ARM_RADIUS_CM = 4.5
# Shirt hem level: a quarter of the torso below the hip joints, about where
# the legs part. The mask's crotch is too soft to measure a length to.
SHIRT_HEM_T = 1.25
# Columns, as fractions of the way from the nose out to each shoulder joint,
# where the top of the shoulders is read for the shirt length.
SHOULDER_TOP_BAND = (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
# Upper thigh is taken this far below the crotch, as a share of body height.
THIGH_BELOW_CROTCH = 0.03
# Ankle bone height as a share of stature: the median lateral malleolus height
# over stature for the 1,739 men of 165-175 cm in ANSUR II (2012). The scale runs
# from the top of the head to the ankle bones, because the outline's lowest
# row is the toes, which reach further down the photo the more they point at
# the camera, and shoe soles add to it.
ANKLE_HEIGHT = 0.0415
# Waist level when the front outline has no narrowing to find (a straight
# figure or a loose top): about where ISO 8559 puts the waist on men.
WAIST_T = 0.6


class PoseError(ValueError):
    """The photo can't be measured; the message is shown to the user."""


@dataclass
class View:
    landmarks: np.ndarray  # (33, 4) normalized x, y, z, visibility
    mask: np.ndarray  # (H, W) bool

    @property
    def height(self) -> int:
        return self.mask.shape[0]

    @property
    def width(self) -> int:
        return self.mask.shape[1]

    def point(self, index: int) -> tuple[float, float]:
        x, y = self.landmarks[index, :2]
        return float(x * self.width), float(y * self.height)

    def visible(self, index: int) -> bool:
        return self.landmarks[index, 3] >= VISIBLE

    def mid(self, a: int, b: int) -> tuple[float, float]:
        """Midpoint of a landmark pair, or the visible one of the two."""
        va, vb = self.visible(a), self.visible(b)
        if va and not vb:
            return self.point(a)
        if vb and not va:
            return self.point(b)
        (xa, ya), (xb, yb) = self.point(a), self.point(b)
        return (xa + xb) / 2, (ya + yb) / 2


def body_extent(mask: np.ndarray) -> tuple[int, int]:
    """First and last rows holding person pixels (top of head, soles)."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        raise PoseError("No person detected. Please make sure you're clearly visible in the frame.")
    return int(rows[0]), int(rows[-1])


def scale_and_floor(view: View, height_cm: float) -> tuple[float, float]:
    """cm per pixel, and the row of the floor under the heels."""
    top, bottom = body_extent(view.mask)
    ankles = [view.point(i)[1] for i in (LEFT_ANKLE, RIGHT_ANKLE) if view.visible(i)]
    if not ankles:
        return height_cm / (bottom - top), float(bottom)
    ankle_y = max(ankles)
    scale = height_cm * (1 - ANKLE_HEIGHT) / (ankle_y - top)
    return scale, ankle_y + height_cm * ANKLE_HEIGHT / scale


def run_at(mask: np.ndarray, y: float, x: float) -> tuple[int, int] | None:
    """[left, right) of the run of person pixels in row y that contains x."""
    row = mask[min(max(round(float(y)), 0), mask.shape[0] - 1)]
    xi = min(max(round(float(x)), 0), row.size - 1)
    if not row[xi]:
        return None
    left = xi
    while left > 0 and row[left - 1]:
        left -= 1
    right = xi + 1
    while right < row.size and row[right]:
        right += 1
    return left, right


def clipped_width(run: tuple[int, int] | None, center: float, half: float) -> float:
    """Run width, cut to center ± half (keeps hands and arms off the torso)."""
    if run is None:
        return 0.0
    return max(0.0, min(run[1], center + half) - max(run[0], center - half))


def ellipse_circumference(width: float, depth: float) -> float:
    """Ramanujan's approximation for an ellipse with these two diameters."""
    a, b = width / 2, depth / 2
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


class Torso:
    """Shoulder line to hip joints in one view; levels are fractions t of it."""

    def __init__(self, view: View):
        self.view = view
        self.shoulder = view.mid(LEFT_SHOULDER, RIGHT_SHOULDER)
        self.hip = view.mid(LEFT_HIP, RIGHT_HIP)
        self.length = self.hip[1] - self.shoulder[1]
        if self.length <= 0:
            raise PoseError("Couldn't detect full body. Please make sure your full body is visible.")

    def y(self, t: float) -> float:
        return self.shoulder[1] + t * self.length

    def t(self, y: float) -> float:
        return (y - self.shoulder[1]) / self.length

    def center_x(self, t: float) -> float:
        return self.shoulder[0] + t * (self.hip[0] - self.shoulder[0])

    def run(self, t: float) -> tuple[int, int] | None:
        return run_at(self.view.mask, self.y(t), self.center_x(t))


def validate_front(view: View) -> None:
    required = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_KNEE, RIGHT_KNEE]
    for index in required:
        x, y = view.landmarks[index, :2]
        if not view.visible(index) or not (0 <= x <= 1 and 0 <= y <= 1):
            raise PoseError("Couldn't detect full body. Please make sure your full body is visible.")

    top, bottom = body_extent(view.mask)
    if top <= 1 or bottom >= view.height - 2:
        raise PoseError("Couldn't detect full body. Please step back so your head and feet are in the frame.")

    (lx, _), (rx, _) = view.point(LEFT_SHOULDER), view.point(RIGHT_SHOULDER)
    _, nose_y = view.point(NOSE)
    _, shoulder_y = view.mid(LEFT_SHOULDER, RIGHT_SHOULDER)
    if abs(lx - rx) < abs(shoulder_y - nose_y) * 1.2:
        raise PoseError("Please step back to show more of your upper body, not just your face.")


def arm_length(view: View, scale: float, shoulder_point_offset: float) -> float | None:
    """Shoulder point to elbow to wrist, averaged over the visible arms. The
    shoulder landmark is the joint centre, so the distance out to the acromion
    (where a sleeve starts) is added."""
    lengths = []
    for s, e, w in [(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)]:
        if all(view.visible(i) for i in (s, e, w)):
            (sx, sy), (ex, ey), (wx, wy) = view.point(s), view.point(e), view.point(w)
            lengths.append(math.hypot(ex - sx, ey - sy) + math.hypot(wx - ex, wy - ey))
    return (float(np.mean(lengths)) + shoulder_point_offset) * scale if lengths else None


def arm_x_at(view: View, y: float) -> float | None:
    """Where the arm's centre line crosses row y in a side photo, using the
    arm nearer the camera; None when no arm reaches that row."""
    sides = [(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)]
    chain = max(sides, key=lambda c: sum(view.landmarks[i, 3] for i in c))
    if not all(view.visible(i) for i in chain):
        return None
    points = [view.point(i) for i in chain]
    for (x0, y0), (x1, y1) in pairwise(points):
        if min(y0, y1) <= y <= max(y0, y1) and y1 != y0:
            return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return None


def find_armpit(torso: Torso, mask: np.ndarray) -> float | None:
    """First level below the shoulders where both arms are clear of the torso."""
    for y in range(int(torso.y(0.05)), int(torso.y(0.6))):
        t = torso.t(y)
        run = torso.run(t)
        if run is None:
            continue
        row = mask[y]
        if row[: run[0]].any() and row[run[1] :].any():
            return t
    return None


def find_crotch(view: View, torso: Torso, bottom: int) -> float:
    """Level where the gap between the legs begins: the first row with any
    background between the two hip joints."""
    x0, x1 = sorted(round(view.point(i)[0]) for i in (LEFT_HIP, RIGHT_HIP))
    for y in range(int(torso.hip[1]), bottom):
        if not view.mask[y, x0 : x1 + 1].all():
            return torso.t(y)
    return 1.3


def measure(front: View, side: View | None, height_cm: float) -> dict[str, float]:
    validate_front(front)
    top, bottom = body_extent(front.mask)
    scale, floor_y = scale_and_floor(front, height_cm)  # cm per front pixel
    torso = Torso(front)
    mask = front.mask

    hip_half = abs(front.point(LEFT_HIP)[0] - front.point(RIGHT_HIP)[0]) * 1.1
    shoulder_gap = abs(front.point(LEFT_SHOULDER)[0] - front.point(RIGHT_SHOULDER)[0])

    def width(t: float, half: float = math.inf) -> float:
        return clipped_width(torso.run(t), torso.center_x(t), half)

    # Shoulder: outer edges of the outline at the shoulder joints.
    shoulder_w = width(0.0)

    # Chest: just below the armpits, where the arms first separate from the
    # torso. With arms against the body, stay within the shoulder joints.
    armpit = find_armpit(torso, mask)
    if armpit is not None:
        chest_t, chest_half = armpit + 0.04, math.inf
    else:
        chest_t, chest_half = 0.3, shoulder_gap * 0.6
    chest_w = width(chest_t, chest_half)

    # Waist: the narrowest level of the lower torso (from mid-torso down, so
    # the dip under the arms isn't taken for it). A narrowest level at either
    # end of the range is no waist, just an outline that keeps widening, so
    # the usual waist level is used then.
    levels = [(float(t), width(t, hip_half)) for t in np.arange(0.55, 0.86, 0.01)]
    narrowest = min(range(len(levels)), key=lambda i: levels[i][1] if levels[i][1] > 0 else math.inf)
    if 0 < narrowest < len(levels) - 1:
        waist_t, waist_w = levels[narrowest]
    else:
        waist_t, waist_w = WAIST_T, width(WAIST_T, hip_half)

    # Hip: the widest level between the hip joints and the crotch.
    crotch_t = find_crotch(front, torso, bottom)
    hip_t, hip_w = max(
        ((t, width(t, hip_half)) for t in np.arange(0.9, max(crotch_t, 0.91), 0.01)),
        key=lambda item: item[1],
    )

    # Thigh: one leg, just below the crotch.
    thigh_y = torso.y(crotch_t) + THIGH_BELOW_CROTCH * (floor_y - top)
    left_hip_x = front.point(LEFT_HIP)[0]
    thigh_run = run_at(mask, thigh_y, left_hip_x)
    thigh_w = 0.0
    if thigh_run is not None:
        left, right = thigh_run
        # Legs still touching: split them at the body's centre line.
        if left < torso.hip[0] < right:
            left, right = (torso.hip[0], right) if left_hip_x > torso.hip[0] else (left, torso.hip[0])
        thigh_w = right - left

    # Neck: the narrowest part of the outline between mouth and shoulders.
    _, mouth_y = front.mid(MOUTH_LEFT, MOUTH_RIGHT)
    neck_x = front.point(NOSE)[0]
    neck_w = min(
        (clipped_width(run_at(mask, y, neck_x), neck_x, math.inf) for y in range(int(mouth_y), int(torso.shoulder[1]))),
        key=lambda w: w if w > 0 else math.inf,
        default=0.0,
    )

    # Shirt length: top of the shoulders beside the neck (averaged over a band
    # of columns, as the slope is steep there) down to the hem level.
    nose_x = front.point(NOSE)[0]
    shoulder_top = float(
        np.mean(
            [
                np.argmax(mask[:, round(nose_x + f * (front.point(i)[0] - nose_x))])
                for i in (LEFT_SHOULDER, RIGHT_SHOULDER)
                for f in SHOULDER_TOP_BAND
            ]
        )
    )

    # Depths from the side photo, at the same torso levels.
    depth: dict[str, float | None] = {"chest": None, "waist": None, "hip": None}
    if side is not None:
        side_scale, _ = scale_and_floor(side, height_cm)
        side_torso = Torso(side)
        arm_reach = ARM_RADIUS_CM / side_scale
        facing_right = side.point(NOSE)[0] > side_torso.shoulder[0]
        for name, t in [("chest", chest_t), ("waist", waist_t), ("hip", hip_t)]:
            run = side_torso.run(t)
            if run is None:
                continue
            arm_x = arm_x_at(side, side_torso.y(t))
            center = side_torso.center_x(t)
            if arm_x is not None and abs(arm_x - center) > arm_reach:
                # An arm held in front of the torso hides its front edge, so
                # the back half (back edge to the shoulder-hip line) is doubled.
                back = run[0] if facing_right else run[1]
                depth[name] = 2 * abs(center - back) * side_scale
            else:
                depth[name] = (run[1] - run[0]) * side_scale

    def round_measure(name: str, width_px: float) -> float:
        width_cm = width_px * scale
        fallback, low, high = DEPTH_RATIO[name]
        measured = depth[name]
        ratio = fallback if not measured else min(max(measured / width_cm, low), high)
        return SHAPE_FACTOR[name] * ellipse_circumference(width_cm, width_cm * ratio)

    measurements = {
        "shoulder_width": shoulder_w * scale,
        "chest_width": chest_w * scale,
        "chest_circumference": round_measure("chest", chest_w),
        "waist_width": waist_w * scale,
        "waist": round_measure("waist", waist_w),
        "hip_width": hip_w * scale,
        "hip": round_measure("hip", hip_w),
        "neck_width": neck_w * scale,
        "neck": ellipse_circumference(neck_w * scale, neck_w * scale),
        "thigh": thigh_w * scale,
        "thigh_circumference": ellipse_circumference(thigh_w * scale, thigh_w * scale),
        "shirt_length": (torso.y(SHIRT_HEM_T) - shoulder_top) * scale,
        # Outseam: waist down to the floor under the heels.
        "trouser_length": (floor_y - torso.y(waist_t)) * scale,
    }
    arm = arm_length(front, scale, max(0.0, (shoulder_w * ACROMION_SHARE - shoulder_gap) / 2))
    if arm is not None:
        measurements["arm_length"] = arm

    return {key: round(value, 1) for key, value in sorted(measurements.items()) if value > 0}
