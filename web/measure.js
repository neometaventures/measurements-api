// @ts-check
/**
 * Body measurements from MediaPipe pose landmarks and a body segmentation
 * mask, run in the browser by index.html (app.js). A line-for-line port of
 * `../measure.py`: keep the two in step.
 *
 * The front photo gives widths, the side photo gives depths, and each
 * circumference is the ellipse through a width and a depth. Everything is
 * scaled from the person's outline (top of head to ankle bones) against the
 * height they enter.
 */

/**
 * @typedef {{ x: number, y: number, visibility: number }} Landmark
 * @typedef {{ width: number, height: number, data: Uint8Array }} Mask
 *   Person pixels, row-major: `data[y * width + x]` is 1 for the person.
 * @typedef {{ landmarks: Landmark[], mask: Mask }} View
 */

const NOSE = 0, MOUTH_LEFT = 9, MOUTH_RIGHT = 10;
const LEFT_SHOULDER = 11, RIGHT_SHOULDER = 12;
const LEFT_ELBOW = 13, RIGHT_ELBOW = 14;
const LEFT_WRIST = 15, RIGHT_WRIST = 16;
const LEFT_HIP = 23, RIGHT_HIP = 24;
const LEFT_KNEE = 25, RIGHT_KNEE = 26;
const LEFT_ANKLE = 27, RIGHT_ANKLE = 28;

const VISIBLE = 0.5;

/** Depth / width of each cross-section: [fallback without a side photo, min, max]
 * (ANSUR II median, 1st and 99th percentiles; see measure.py). */
const DEPTH_RATIO = {
  chest: [0.69, 0.58, 0.8],
  waist: [0.72, 0.62, 0.88],
  hip: [0.71, 0.6, 0.83],
};
/** Tape around the torso over the ellipse through the same breadth and depth
 * (chest is assumed from waist and hip; see measure.py). */
const SHAPE_FACTOR = { chest: 1.072, waist: 1.054, hip: 1.089 };
/** Acromion breadth over breadth across the deltoids (outline's outer edges). */
const ACROMION_SHARE = 0.815;

/** Roughly half an upper arm's thickness (see measure.py). */
const ARM_RADIUS_CM = 4.5;
/** Shirt hem level: a quarter of the torso below the hip joints, about where
 * the legs part. The mask's crotch is too soft to measure a length to. */
const SHIRT_HEM_T = 1.25;
/** Columns, as fractions of the way from the nose out to each shoulder joint,
 * where the top of the shoulders is read for the shirt length. */
const SHOULDER_TOP_BAND = [0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
/** Upper thigh is taken this far below the crotch, as a share of body height. */
const THIGH_BELOW_CROTCH = 0.03;
/** Ankle bone height as a share of stature; the scale runs from the top of the
 * head to the ankle bones (see measure.py). */
const ANKLE_HEIGHT = 0.0415;
/** Waist level when the front outline has no narrowing to find. */
const WAIST_T = 0.6;

/** The photo can't be measured; the message is shown to the user. */
export class PoseError extends Error {}

const FULL_BODY = "Couldn't detect full body. Please make sure your full body is visible.";

const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
const range = (start, stop, step = 1) => {
  const values = [];
  // Matches numpy.arange: steps are counted, so float steps don't drift.
  const count = Math.max(0, Math.ceil((stop - start) / step));
  for (let i = 0; i < count; i++) values.push(start + i * step);
  return values;
};
/** Python's round(): halves go to the even neighbour. */
const pyRound = (value, digits) => {
  const factor = 10 ** digits;
  const scaled = value * factor;
  const floor = Math.floor(scaled);
  const diff = scaled - floor;
  const rounded = diff > 0.5 || (diff === 0.5 && floor % 2 !== 0) ? floor + 1 : floor;
  return rounded / factor;
};
/** Python's round() to an integer. */
const pyRoundInt = (value) => pyRound(value, 0);

const at = (mask, x, y) => mask.data[y * mask.width + x] === 1;

class Photo {
           landmarks;
           mask;

  constructor(landmarks, mask) {
    this.landmarks = landmarks;
    this.mask = mask;
  }

  get height() {
    return this.mask.height;
  }

  get width() {
    return this.mask.width;
  }

  point(index) {
    const { x, y } = this.landmarks[index];
    return [x * this.width, y * this.height];
  }

  visible(index) {
    return this.landmarks[index].visibility >= VISIBLE;
  }

  /** Midpoint of a landmark pair, or the visible one of the two. */
  mid(a, b) {
    const va = this.visible(a), vb = this.visible(b);
    if (va && !vb) return this.point(a);
    if (vb && !va) return this.point(b);
    const [xa, ya] = this.point(a), [xb, yb] = this.point(b);
    return [(xa + xb) / 2, (ya + yb) / 2];
  }
}

/** First and last rows holding person pixels (top of head, soles). */
function bodyExtent(mask) {
  let top = -1, bottom = -1;
  for (let y = 0; y < mask.height; y++) {
    const row = mask.data.subarray(y * mask.width, (y + 1) * mask.width);
    if (row.includes(1)) {
      if (top < 0) top = y;
      bottom = y;
    }
  }
  if (top < 0) throw new PoseError("No person detected. Please make sure you're clearly visible in the frame.");
  return [top, bottom];
}

/** cm per pixel, and the row of the floor under the heels. */
function scaleAndFloor(view, heightCm) {
  const [top, bottom] = bodyExtent(view.mask);
  const ankles = [LEFT_ANKLE, RIGHT_ANKLE].filter((i) => view.visible(i)).map((i) => view.point(i)[1]);
  if (ankles.length === 0) return [heightCm / (bottom - top), bottom];
  const ankleY = Math.max(...ankles);
  const scale = (heightCm * (1 - ANKLE_HEIGHT)) / (ankleY - top);
  return [scale, ankleY + (heightCm * ANKLE_HEIGHT) / scale];
}

/** [left, right) of the run of person pixels in row y that contains x. */
function runAt(mask, y, x) {
  const row = clamp(pyRoundInt(y), 0, mask.height - 1);
  const xi = clamp(pyRoundInt(x), 0, mask.width - 1);
  if (!at(mask, xi, row)) return null;
  let left = xi;
  while (left > 0 && at(mask, left - 1, row)) left--;
  let right = xi + 1;
  while (right < mask.width && at(mask, right, row)) right++;
  return [left, right];
}

/** Run width, cut to center ± half (keeps hands and arms off the torso). */
function clippedWidth(run, center, half) {
  if (!run) return 0;
  return Math.max(0, Math.min(run[1], center + half) - Math.max(run[0], center - half));
}

/** Ramanujan's approximation for an ellipse with these two diameters. */
function ellipseCircumference(width, depth) {
  const a = width / 2, b = depth / 2;
  return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
}

/** Shoulder line to hip joints in one view; levels are fractions t of it. */
class Torso {
           shoulder;
           hip;
           length;
           view;

  constructor(view) {
    this.view = view;
    this.shoulder = view.mid(LEFT_SHOULDER, RIGHT_SHOULDER);
    this.hip = view.mid(LEFT_HIP, RIGHT_HIP);
    this.length = this.hip[1] - this.shoulder[1];
    if (this.length <= 0) throw new PoseError(FULL_BODY);
  }

  y(t) {
    return this.shoulder[1] + t * this.length;
  }

  t(y) {
    return (y - this.shoulder[1]) / this.length;
  }

  centerX(t) {
    return this.shoulder[0] + t * (this.hip[0] - this.shoulder[0]);
  }

  run(t) {
    return runAt(this.view.mask, this.y(t), this.centerX(t));
  }
}

function validateFront(view) {
  const required = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_KNEE, RIGHT_KNEE];
  for (const index of required) {
    const { x, y } = view.landmarks[index];
    if (!view.visible(index) || !(x >= 0 && x <= 1 && y >= 0 && y <= 1)) throw new PoseError(FULL_BODY);
  }

  const [top, bottom] = bodyExtent(view.mask);
  if (top <= 1 || bottom >= view.height - 2) {
    throw new PoseError("Couldn't detect full body. Please step back so your head and feet are in the frame.");
  }

  const [lx] = view.point(LEFT_SHOULDER), [rx] = view.point(RIGHT_SHOULDER);
  const [, noseY] = view.point(NOSE);
  const [, shoulderY] = view.mid(LEFT_SHOULDER, RIGHT_SHOULDER);
  if (Math.abs(lx - rx) < Math.abs(shoulderY - noseY) * 1.2) {
    throw new PoseError("Please step back to show more of your upper body, not just your face.");
  }
}

const ARMS = [
  [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST],
  [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
];

/** Shoulder point to elbow to wrist, averaged over the visible arms. The
 * shoulder landmark is the joint centre, so the distance out to the acromion
 * (where a sleeve starts) is added. */
function armLength(view, scale, shoulderPointOffset) {
  const lengths = ARMS.filter((chain) => chain.every((i) => view.visible(i))).map(([s, e, w]) => {
    const [sx, sy] = view.point(s), [ex, ey] = view.point(e), [wx, wy] = view.point(w);
    return Math.hypot(ex - sx, ey - sy) + Math.hypot(wx - ex, wy - ey);
  });
  if (lengths.length === 0) return null;
  const mean = lengths.reduce((sum, value) => sum + value, 0) / lengths.length;
  return (mean + shoulderPointOffset) * scale;
}

/** Where the arm's centre line crosses row y in a side photo, using the arm
 * nearer the camera; null when no arm reaches that row. */
function armXAt(view, y) {
  const visibility = (chain) =>
    chain.reduce((sum, i) => sum + view.landmarks[i].visibility, 0);
  // Python's max() keeps the first of equal keys.
  const chain = visibility(ARMS[1]) > visibility(ARMS[0]) ? ARMS[1] : ARMS[0];
  if (!chain.every((i) => view.visible(i))) return null;
  const points = chain.map((i) => view.point(i));
  for (let i = 0; i < points.length - 1; i++) {
    const [x0, y0] = points[i], [x1, y1] = points[i + 1];
    if (Math.min(y0, y1) <= y && y <= Math.max(y0, y1) && y1 !== y0) {
      return x0 + ((y - y0) / (y1 - y0)) * (x1 - x0);
    }
  }
  return null;
}

/** First level below the shoulders where both arms are clear of the torso. */
function findArmpit(torso, mask) {
  for (let y = Math.trunc(torso.y(0.05)); y < Math.trunc(torso.y(0.6)); y++) {
    const t = torso.t(y);
    const run = torso.run(t);
    if (!run) continue;
    const row = mask.data.subarray(y * mask.width, (y + 1) * mask.width);
    if (row.subarray(0, run[0]).includes(1) && row.subarray(run[1]).includes(1)) return t;
  }
  return null;
}

/** Level where the gap between the legs begins: the first row with any
 * background between the two hip joints. */
function findCrotch(view, torso, bottom) {
  const [x0, x1] = [LEFT_HIP, RIGHT_HIP].map((i) => pyRoundInt(view.point(i)[0])).sort((a, b) => a - b);
  const mask = view.mask;
  for (let y = Math.trunc(torso.hip[1]); y < bottom; y++) {
    if (mask.data.subarray(y * mask.width + x0, y * mask.width + x1 + 1).includes(0)) return torso.t(y);
  }
  return 1.3;
}

/** Topmost person pixel in column x. */
function columnTop(mask, x) {
  for (let y = 0; y < mask.height; y++) if (at(mask, x, y)) return y;
  return 0;
}

export function measure(frontView, sideView, heightCm) {
  const front = new Photo(frontView.landmarks, frontView.mask);
  validateFront(front);
  const [top, bottom] = bodyExtent(front.mask);
  const [scale, floorY] = scaleAndFloor(front, heightCm); // cm per front pixel
  const torso = new Torso(front);
  const mask = front.mask;

  const hipHalf = Math.abs(front.point(LEFT_HIP)[0] - front.point(RIGHT_HIP)[0]) * 1.1;
  const shoulderGap = Math.abs(front.point(LEFT_SHOULDER)[0] - front.point(RIGHT_SHOULDER)[0]);

  const width = (t, half = Infinity) => clippedWidth(torso.run(t), torso.centerX(t), half);

  // Shoulder: outer edges of the outline at the shoulder joints.
  const shoulderW = width(0);

  // Chest: just below the armpits, where the arms first separate from the
  // torso. With arms against the body, stay within the shoulder joints.
  const armpit = findArmpit(torso, mask);
  const [chestT, chestHalf] = armpit !== null ? [armpit + 0.04, Infinity] : [0.3, shoulderGap * 0.6];
  const chestW = width(chestT, chestHalf);

  // Waist: the narrowest level of the lower torso (from mid-torso down, so
  // the dip under the arms isn't taken for it). A narrowest level at either
  // end of the range is no waist, so the usual waist level is used then.
  const waistLevels = range(0.55, 0.86, 0.01).map((t) => [t, width(t, hipHalf)]);
  const waistKey = (w) => (w > 0 ? w : Infinity);
  let narrowest = 0;
  waistLevels.forEach((level, i) => {
    if (waistKey(level[1]) < waistKey(waistLevels[narrowest][1])) narrowest = i;
  });
  const [waistT, waistW] =
    narrowest > 0 && narrowest < waistLevels.length - 1 ? waistLevels[narrowest] : [WAIST_T, width(WAIST_T, hipHalf)];

  // Hip: the widest level between the hip joints and the crotch.
  const crotchT = findCrotch(front, torso, bottom);
  let hipT = 0, hipW = -Infinity;
  for (const t of range(0.9, Math.max(crotchT, 0.91), 0.01)) {
    const w = width(t, hipHalf);
    if (w > hipW) [hipT, hipW] = [t, w];
  }

  // Thigh: one leg, just below the crotch.
  const thighY = torso.y(crotchT) + THIGH_BELOW_CROTCH * (floorY - top);
  const leftHipX = front.point(LEFT_HIP)[0];
  const thighRun = runAt(mask, thighY, leftHipX);
  let thighW = 0;
  if (thighRun) {
    let [left, right] = thighRun;
    // Legs still touching: split them at the body's centre line.
    if (left < torso.hip[0] && torso.hip[0] < right) {
      [left, right] = leftHipX > torso.hip[0] ? [torso.hip[0], right] : [left, torso.hip[0]];
    }
    thighW = right - left;
  }

  // Neck: the narrowest part of the outline between mouth and shoulders.
  const [, mouthY] = front.mid(MOUTH_LEFT, MOUTH_RIGHT);
  const neckX = front.point(NOSE)[0];
  let neckW = 0, neckKey = Infinity;
  for (let y = Math.trunc(mouthY); y < Math.trunc(torso.shoulder[1]); y++) {
    const w = clippedWidth(runAt(mask, y, neckX), neckX, Infinity);
    const key = w > 0 ? w : Infinity;
    if (key < neckKey) [neckW, neckKey] = [w, key];
  }

  // Shirt length: top of the shoulders beside the neck (averaged over a band
  // of columns, as the slope is steep there) down to the hem level.
  const noseX = front.point(NOSE)[0];
  const shoulderTops = [LEFT_SHOULDER, RIGHT_SHOULDER].flatMap((i) =>
    SHOULDER_TOP_BAND.map((f) => columnTop(mask, pyRoundInt(noseX + f * (front.point(i)[0] - noseX))))
);
  const shoulderTop = shoulderTops.reduce((sum, y) => sum + y, 0) / shoulderTops.length;

  // Depths from the side photo, at the same torso levels.
  const depth = { chest: null, waist: null, hip: null };
  if (sideView) {
    const side = new Photo(sideView.landmarks, sideView.mask);
    const [sideScale] = scaleAndFloor(side, heightCm);
    const sideTorso = new Torso(side);
    const armReach = ARM_RADIUS_CM / sideScale;
    const facingRight = side.point(NOSE)[0] > sideTorso.shoulder[0];
    for (const [name, t] of [["chest", chestT], ["waist", waistT], ["hip", hipT]]) {
      const run = sideTorso.run(t);
      if (!run) continue;
      const armX = armXAt(side, sideTorso.y(t));
      const center = sideTorso.centerX(t);
      if (armX !== null && Math.abs(armX - center) > armReach) {
        // An arm held in front of the torso hides its front edge, so the
        // back half (back edge to the shoulder-hip line) is doubled.
        const back = facingRight ? run[0] : run[1];
        depth[name] = 2 * Math.abs(center - back) * sideScale;
      } else {
        depth[name] = (run[1] - run[0]) * sideScale;
      }
    }
  }

  const roundMeasure = (name, widthPx) => {
    const widthCm = widthPx * scale;
    const [fallback, low, high] = DEPTH_RATIO[name];
    const measured = depth[name];
    const ratio = !measured ? fallback : clamp(measured / widthCm, low, high);
    return SHAPE_FACTOR[name] * ellipseCircumference(widthCm, widthCm * ratio);
  };

  const measurements = {
    shoulder_width: shoulderW * scale,
    chest_width: chestW * scale,
    chest_circumference: roundMeasure("chest", chestW),
    waist_width: waistW * scale,
    waist: roundMeasure("waist", waistW),
    hip_width: hipW * scale,
    hip: roundMeasure("hip", hipW),
    neck_width: neckW * scale,
    neck: ellipseCircumference(neckW * scale, neckW * scale),
    thigh: thighW * scale,
    thigh_circumference: ellipseCircumference(thighW * scale, thighW * scale),
    shirt_length: (torso.y(SHIRT_HEM_T) - shoulderTop) * scale,
    // Outseam: waist down to the floor under the heels.
    trouser_length: (floorY - torso.y(waistT)) * scale,
  };
  const arm = armLength(front, scale, Math.max(0, (shoulderW * ACROMION_SHARE - shoulderGap) / 2));
  if (arm !== null) measurements.arm_length = arm;

  return Object.fromEntries(
    Object.entries(measurements)
      .sort(([a], [b]) => (a < b ? -1 : 1))
      .filter(([, value]) => value > 0)
      .map(([key, value]) => [key, pyRound(value, 1)])
);
}
