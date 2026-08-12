# ArcaneTable

A projected Blackjack table: a Python/OpenCV card detector watches a physical
card table through a webcam and sends card events over OSC to a Processing
sketch, which renders the game and projects it back onto the table.

- [`ArcaneTable/`](ArcaneTable/) — the Processing sketch (`ArcaneTable.pde` +
  supporting `.pde` files). Renders the game and listens for OSC from the
  detector.
- [`OpenCV-Playing-Card-Detector-master/`](OpenCV-Playing-Card-Detector-master/) —
  the Python/OpenCV card detector (`CardDetector2.py`). Watches the webcam,
  identifies cards, and sends OSC events to Processing.

The two halves talk to each other over OSC on `127.0.0.1` (Processing listens
on port `12000`, the detector listens on port `12001`) — no network setup
needed beyond running both on the same machine.

## Mac setup

### 1. Clone the repo

```bash
git clone https://github.com/PresleyFalkenburg/ArcaneTable.git
cd ArcaneTable
```

### 2. Install Processing

Download Processing for macOS from [processing.org](https://processing.org/download)
and open [`ArcaneTable/ArcaneTable.pde`](ArcaneTable/ArcaneTable.pde).

Install the two libraries the sketch needs via **Sketch → Import Library →
Manage Libraries**:

- `oscP5`
- `netP5`

Both are cross-platform Java libraries — no code changes are needed on Mac.

### 3. Set up Python

Install Python 3 (via [python.org](https://www.python.org/downloads/macos/)
or Homebrew: `brew install python`), then install the detector's
dependencies:

```bash
cd OpenCV-Playing-Card-Detector-master
pip3 install opencv-python numpy python-osc
```

### 4. Grant camera permission

macOS gates webcam access per-app. The first time you run `CardDetector2.py`,
whatever launched Python (Terminal, iTerm, VS Code, etc.) will trigger a
camera permission prompt — accept it. If you miss the prompt, add it manually
under **System Settings → Privacy & Security → Camera**.

### 5. Check the camera index

The detector opens the camera with `cv2.VideoCapture(src)`, where `src=0` by
default (see the `VideoStream.VideoStream(...)` call near the top of
[`CardDetector2.py`](OpenCV-Playing-Card-Detector-master/CardDetector2.py)).
On Mac this uses the AVFoundation backend automatically. If you have more
than one camera (e.g. a built-in FaceTime camera plus a USB capture camera)
and the wrong feed opens, try changing that `0` to `1`, `2`, etc.

### 6. Arrange the projector

Neither `.pde` file forces fullscreen or a specific window position — the
sketch just opens a normal 1280×720 window. Arrange your displays under
**System Settings → Displays**, then drag the Processing window over to the
projector output.

### 7. Run it

Start the detector first — it will ask you to click the 4 corners of the
physical game space in the camera view:

```bash
python3 CardDetector2.py
```

Then run the Processing sketch (`ArcaneTable/ArcaneTable.pde`) in the
Processing IDE. The two connect automatically over OSC on localhost.

**Game controls (Processing window):**

- `D` — Deal new round
- `S` — Stand (player → dealer turn, or resolve)
- `R` — Reset current round
- `M` — Toggle stealth mode (brief projector dim so the camera gets a
  cleaner capture window)

**Demo mode (no camera):**

- Left-click — add a random face-up card at cursor
- Right-click — add a face-down card at cursor

**Detector controls (OpenCV window):**

- `T` — Enter training mode (capture new rank/suit templates into
  `Card_Imgs/`)
- `N` — Clear all slots (start a new round)
- `R` — Re-define the 4 game-space corners
- `Q` — Quit
