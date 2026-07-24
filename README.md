# Hand Gesture Particle Universe

Your webcam detects hand gestures (using MediaPipe), and thousands of
particles in the other window smoothly morph into different shapes
depending on the gesture — same concept as the video you sent.

## Gesture -> shape

| Gesture                          | Shape             |
|-----------------------------------|-------------------|
| Fist (all fingers closed)        | "I LOVE YOU" text |
| Only index finger up             | Saturn (orange)   |
| Index + middle finger (peace)    | Blue particle cloud |
| Open palm (4-5 fingers)          | Heart symbol (pink) |

## How to run in VSCode

1. Open this folder in VSCode.
2. Create a virtual environment (recommended, keeps things clean):
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # macOS/Linux: source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run it:
   ```bash
   python main.py
   ```
5. Two windows will appear: one webcam feed with the hand skeleton, and
   one 3D particle canvas. Place them side by side like in the video.
6. Press `ESC` in the webcam window to quit.

## Important notes

- **The AI model (`hand_landmarker.task`)** downloads itself automatically
  (~10MB) the first time you run `python main.py` — make sure your
  computer is online for that first run. After that it's saved in the
  project folder and won't need to download again.
- This project uses the **MediaPipe Tasks API** (not the old
  `mp.solutions`, since Google removed that legacy API in recent
  mediapipe releases).

## Troubleshooting

- **Webcam won't open**: change `CAM_INDEX = 0` in `main.py` to `1` or `2`
  (common if you have more than one camera / a virtual camera).
- **mediapipe fails to install**: mediapipe needs Python 3.9–3.12. Check
  your version with `python --version`.
- **Gesture detection feels unstable**: the thumb is the hardest finger
  to read reliably with this simple finger-counting approach — fist,
  index, and peace intentionally don't depend on the thumb at all. If
  you want more precision, the thresholds live in `hand_tracker.py`
  inside the `_finger_states` method.
- **Particle rendering is heavy on FPS**: lower `PARTICLE_COUNT` in
  `main.py` (e.g. from 2500 down to 1200).

## File structure

- `main.py` — main loop: reads the webcam, detects the gesture, renders
  the particles.
- `hand_tracker.py` — MediaPipe Hands wrapper + finger-counting / mode
  logic.
- `particles.py` — target shape generators (cloud/saturn/love/heart) and
  the morphing system (position & color lerp every frame).

## Ideas for further development

- Add a new gesture (e.g. rock sign -> a different shape) in
  `hand_tracker.py` and `particles.py`. Add a new `SHAPE_...` constant
  in both files, register the shape function in `SHAPE_FUNCS`
  (particles.py), then map it to a finger condition in `process()`
  (hand_tracker.py).
- Change the "I LOVE YOU" text in `particles.py` (`_shape_text`) to a
  different string.
- The `love` and `heart` shapes intentionally don't spin (see
  `main.py`) so they stay readable/visible from the front — any new
  flat shape should probably be added to that same rotation exception.
- Add particle trails/fade for a more dramatic effect.
- `galaxy` (purple spiral) is still defined in `particles.py` but isn't
  currently mapped to any gesture — just wire it back up if you want to
  use it again.
