// @ts-check
/**
 * Measures a person from a front photo, an optional side photo and their
 * height, entirely in the browser: MediaPipe's pose landmarker finds the body
 * and its outline, and measure.js turns them into measurements (the same
 * method as the Python API). Photos never leave the device.
 */
import {
  FilesetResolver,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import { measure, PoseError } from "./measure.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
/** Same model file as the Python API (models/pose_landmarker_heavy.task). */
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task";

/** Measurement keys in display order, with their labels. */
const LABELS = {
  shoulder_width: "Shoulder width",
  chest_circumference: "Chest",
  waist: "Waist",
  hip: "Hip",
  neck: "Neck",
  arm_length: "Arm length",
  shirt_length: "Shirt length",
  trouser_length: "Trouser length (outseam)",
  thigh_circumference: "Thigh",
  chest_width: "Chest width (front)",
  waist_width: "Waist width (front)",
  hip_width: "Hip width (front)",
  neck_width: "Neck width (front)",
  thigh: "Thigh width (front)",
};

/** @param {string} id */
const $ = (id) => /** @type {HTMLElement} */ (document.getElementById(id));
const form = /** @type {HTMLFormElement} */ ($("measure-form"));
const status = $("status");
const results = $("results");
const submit = /** @type {HTMLButtonElement} */ ($("submit"));

/** @type {Promise<any> | null} */
let landmarkerPromise = null;

function getLandmarker() {
  landmarkerPromise ??= (async () => {
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    return PoseLandmarker.createFromOptions(vision, {
      // Segmentation masks need the GPU delegate in the JS build.
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
      runningMode: "IMAGE",
      numPoses: 1,
      outputSegmentationMasks: true,
    });
  })();
  landmarkerPromise.catch(() => (landmarkerPromise = null));
  return landmarkerPromise;
}

/**
 * Pose landmarks and person mask for a photo, upright per its EXIF.
 * @param {File} file
 * @returns {Promise<import("./measure.js").View | null>}
 */
async function detect(file) {
  const landmarker = await getLandmarker();
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  try {
    const result = landmarker.detect(bitmap);
    const mask = result.segmentationMasks?.[0];
    const landmarks = result.landmarks?.[0];
    if (!mask || !landmarks) {
      mask?.close();
      return null;
    }
    const values = mask.getAsFloat32Array();
    const data = new Uint8Array(values.length);
    for (let i = 0; i < values.length; i++) data[i] = values[i] > 0.5 ? 1 : 0;
    const view = {
      landmarks: landmarks.map((/** @type {any} */ p) => ({ x: p.x, y: p.y, visibility: p.visibility ?? 0 })),
      mask: { width: mask.width, height: mask.height, data },
    };
    mask.close();
    return view;
  } finally {
    bitmap.close();
  }
}

/** Tints the detected outline over the photo, so people can see what was measured.
 * @param {HTMLCanvasElement} canvas @param {File} file @param {import("./measure.js").Mask} mask */
async function drawOutline(canvas, file, mask) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  canvas.width = mask.width;
  canvas.height = mask.height;
  const context = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  context.drawImage(bitmap, 0, 0, mask.width, mask.height);
  bitmap.close();
  const pixels = context.getImageData(0, 0, mask.width, mask.height);
  for (let i = 0; i < mask.data.length; i++) {
    if (!mask.data[i]) continue;
    const p = i * 4;
    pixels.data[p] = pixels.data[p] * 0.55 + 234 * 0.45;
    pixels.data[p + 1] = pixels.data[p + 1] * 0.55 + 88 * 0.45;
    pixels.data[p + 2] = pixels.data[p + 2] * 0.55 + 12 * 0.45;
  }
  context.putImageData(pixels, 0, 0);
  canvas.hidden = false;
}

/** @param {string} message @param {"info" | "error"} [tone] */
function setStatus(message, tone = "info") {
  status.textContent = message;
  status.dataset.tone = tone;
}

/** @param {Record<string, number>} measurements @param {boolean} sideUsed */
function showResults(measurements, sideUsed) {
  const rows = Object.entries(LABELS)
    .filter(([key]) => measurements[key] !== undefined)
    .map(
      ([key, label]) =>
        `<tr><th scope="row">${label}</th><td>${measurements[key].toFixed(1)}</td><td>${(measurements[key] / 2.54).toFixed(1)}</td></tr>`
    )
    .join("");
  $("results-body").innerHTML = rows;
  $("results-note").textContent = sideUsed
    ? "Depths come from the side photo where the arms were clear of the body."
    : "No side photo, so body depths are typical proportions. Add one for better rounds.";
  results.hidden = false;
}

/** Shows a picked photo in its slot. */
for (const name of ["front", "side"]) {
  const input = /** @type {HTMLInputElement} */ ($(`${name}-input`));
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    const preview = /** @type {HTMLImageElement} */ ($(`${name}-preview`));
    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.hidden = !file;
    if (file) preview.src = URL.createObjectURL(file);
    $(`${name}-slot`).classList.toggle("has-photo", Boolean(file));
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const front = /** @type {HTMLInputElement} */ ($("front-input")).files?.[0];
  const side = /** @type {HTMLInputElement} */ ($("side-input")).files?.[0] ?? null;
  const heightCm = Number(/** @type {HTMLInputElement} */ ($("height")).value);
  if (!front) return setStatus("Add a front photo first.", "error");
  if (!(heightCm >= 50 && heightCm <= 250)) return setStatus("Enter a height between 50 and 250 cm.", "error");

  submit.disabled = true;
  results.hidden = true;
  const started = performance.now();
  try {
    setStatus(landmarkerPromise ? "Measuring…" : "Loading the body model (about 30 MB, once)…");
    await getLandmarker();
    setStatus("Measuring…");
    const frontView = await detect(front);
    if (!frontView) throw new PoseError("No person detected. Please make sure you're clearly visible in the frame.");
    const sideView = side ? await detect(side) : null;
    const measurements = measure(frontView, sideView, heightCm);
    await drawOutline(/** @type {HTMLCanvasElement} */ ($("outline")), front, frontView.mask);
    showResults(measurements, sideView !== null);
    setStatus(`Done in ${((performance.now() - started) / 1000).toFixed(1)}s.`);
    // Read by scripts that compare this page with the Python API.
    Object.assign(window, { lastResult: { measurements, side_used: sideView !== null } });
  } catch (error) {
    console.error(error);
    setStatus(
      error instanceof PoseError ? error.message : "Couldn't measure these photos. Check your connection and try again.",
      "error"
    );
  } finally {
    submit.disabled = false;
  }
});
