# Live Measurements API

Body measurements for tailoring from a front photo, an optional side photo and the person's height.

Two ways to use it, both with the same method and the same MediaPipe model (Pose Landmarker heavy, `mediapipe` 1.3.0):

- **`POST /upload_images`**: a Flask API that measures on the server.
- **`/`**: a web page that measures in the browser. The photos never leave the device. It only needs static hosting (it's served by the Flask app too).

## Run

```bash
uv sync
uv run app.py          # http://localhost:8001 (PORT to change)
```

The model (about 30 MB) downloads to `models/` on first start. Set `POSE_MODEL_PATH` to use another copy.

## API

`POST /upload_images`, `multipart/form-data`:

| Field | |
|---|---|
| `front` | Front photo, head to feet in frame (required) |
| `left_side` | Side photo, turned to the left, arms straight down (optional, improves chest, waist and hip) |
| `height_cm` | Height in cm, 50 to 250 (default 152) |

```bash
curl -F front=@front.jpeg -F left_side=@left_side.jpeg -F height_cm=170 http://localhost:8001/upload_images
```

Response:

```json
{
  "measurements": {
    "shoulder_width": 45.2, "chest_circumference": 90.5, "waist": 87.6, "hip": 112.0,
    "neck": 41.0, "arm_length": 55.8, "shirt_length": 74.2, "trouser_length": 103.7,
    "thigh_circumference": 52.0, "chest_width": 30.7, "waist_width": 32.2,
    "hip_width": 40.0, "neck_width": 13.0, "thigh": 16.6
  },
  "debug_info": { "user_height_cm": 170.0, "side_used": true }
}
```

All values are in cm. When the pose can't be measured the API returns 400 with `{"error", "pose": "front", "code": "INVALID_POSE"}`.

## How it works

1. MediaPipe finds the body landmarks and a person mask in each photo.
2. The distance from the top of the head (top of the mask) to the ankle bones (landmarks) sets the cm-per-pixel scale, taken as 95.85% of the given height (the ankle bone sits at about 4.15% of stature in the ANSUR II survey). Measuring to the mask's lowest row instead would count the shoe soles and the toes, which reach further down the photo the more they point at the camera.
3. Widths are read from the mask at torso levels set by the landmarks: chest just below the armpits, waist at the narrowest point (or at the usual waist level when the outline doesn't narrow), hip at the widest point above the crotch.
4. The side photo gives depths at the same levels. Where an arm hangs in front of the body and hides the front edge, the depth is twice the distance from the back edge to the shoulder-to-hip line. Without a side photo, typical depth-to-width ratios are used.
5. Rounds come from an ellipse of that width and depth. For chest, waist and hip it is scaled up to the torso's boxier shape (waist and hip factors and all depth ratios from the 4,082 men of the ANSUR II survey; the chest factor is assumed from those two, as ANSUR measures chest breadth with the caliper pressed onto the rib cage); neck and thigh are taken as circles. The arm length runs from the acromion, over the elbow, to the wrist. The trouser length (outseam) runs from the waist to the floor under the heels.

These are estimates. Fitted clothes, a plain background and the camera at waist height help; check important measurements with a tape.

## Files

- `app.py`: the Flask API, and serves `web/`.
- `measure.py`: the measuring method.
- `web/measure.js`: the same method for the browser; keep it in step with `measure.py`.
- `web/app.js`, `web/index.html`: the browser page.
