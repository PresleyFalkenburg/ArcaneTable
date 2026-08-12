############## Arcane Table — ChangeDetect.py ###############
#
# "What changed on the table?"  Three complementary answers, all
# computed on the WARPED game space so every mask lines up 1:1 with the
# pixels CardDetector2.py already reasons about.
#
#   1. MOG2 background subtraction — a per-pixel statistical model of
#      how the table normally looks.  Foreground = anything that no
#      longer fits the model.  Adapts to slow drift (ambient light
#      changing, sun moving across the room).
#
#   2. Plate diff — absdiff against ONE snapshot of the empty table.
#      Unlike MOG2 this never decays, so a card that has sat still for
#      two minutes is still foreground.  Goes stale if the camera or
#      the table gets bumped.
#
#   3. Frame-to-frame diff — |now - previous trusted frame|.  Not "what
#      is on the table" but "what is moving right now" — a hand
#      reaching in, a card mid-placement.  Collapsed to the scalar
#      motion_frac, which is what you want for "has the scene settled?"
#
# ── THE PROJECTOR PROBLEM ────────────────────────────────────────────
# This table is projected onto.  The projector repaints it whenever the
# game state changes, so to a naive background model the "background"
# is never stable and every diff saturates.  Worse, stealth mode is
# deliberately cycling the projector bright→dark about once a second,
# which a frame-to-frame diff reads as the whole table changing at once.
#
# So the caller must only feed frames that are comparable to each
# other — in stealth mode, the DARK dip frames only.  update() knows
# nothing about stealth; it simply assumes each frame handed to it
# belongs to the same lighting regime as the previous one.
#
# ── THE STATIONARY-CARD PROBLEM ──────────────────────────────────────
# MOG2's entire purpose is to absorb whatever stops moving.  A card
# that is dealt and then left alone becomes background within `history`
# frames — exactly backwards for us.  That is why learning_rate is a
# per-call argument rather than baked into the model: CardDetector2.py
# passes a real rate only while a round is NOT in play (table empty or
# being cleared) and 0.0 once cards are down.

import cv2
import numpy as np

### ---- TUNING ---- ###

MOG2_HISTORY       = 120     # frames of table history in the model
MOG2_VAR_THRESHOLD = 32      # lower = more sensitive foreground
MOG2_SHADOWS       = True    # separates card shadows from the card itself

PLATE_DIFF_THRESH  = 28      # gray levels vs. empty-table plate
MOTION_DIFF_THRESH = 22      # gray levels vs. previous trusted frame

# Fraction of game-space pixels that must be moving before we call the
# scene "unsettled".  0.0015 of 1280×720 ≈ 1400 px — well under a card
# (~8000 px min) but comfortably over sensor noise.
MOTION_QUIET_FRAC  = 0.0015

# Morphology.  OPEN kills speckle, CLOSE fills the card interior (a
# white card on a light table only lights up around its edges).
OPEN_K   = 5
CLOSE_K  = 15
DILATE_K = 15                # slack when using a mask to gate edges

font = cv2.FONT_HERSHEY_SIMPLEX


class ChangeMonitor:
    """Rolling change analysis over the warped game space.

    Read after each update():
        fg_mask      MOG2 hard foreground (uint8 0/255)
        shadow_mask  MOG2 shadow pixels — useful for seeing why a
                     contour is fatter than the card that cast it
        plate_mask   difference vs. the empty-table plate
        motion_mask  difference vs. the previous trusted frame
        motion_frac  fraction of pixels in motion_mask (0.0 - 1.0)
    """

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_VAR_THRESHOLD,
            detectShadows=MOG2_SHADOWS)

        blank = np.zeros((h, w), np.uint8)
        self.fg_mask     = blank.copy()
        self.shadow_mask = blank.copy()
        self.plate_mask  = blank.copy()
        self.motion_mask = blank.copy()

        self.plate       = None   # grayscale snapshot of the empty table
        self.prev        = None   # previous trusted frame, grayscale
        self.motion_frac = 0.0
        self.n_updates   = 0

        self._k_open   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (OPEN_K, OPEN_K))
        self._k_close  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (CLOSE_K, CLOSE_K))
        self._k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (DILATE_K, DILATE_K))

    # ── Internals ────────────────────────────────────────────────────

    @staticmethod
    def _prep(game_view):
        """Grayscale + blur.  Gray rather than colour because the
        projector tints the table and we do not want a colour cast
        reading as a change."""
        gray = cv2.cvtColor(game_view, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _clean(self, mask):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)
        return mask

    # ── Public API ───────────────────────────────────────────────────

    def capture_plate(self, game_view):
        """Snapshot the CURRENT frame as the empty-table reference.
        Only meaningful if the table really is empty right now."""
        self.plate = self._prep(game_view)

    def has_plate(self):
        return self.plate is not None

    def update(self, game_view, learning_rate):
        """Feed one trusted frame.

        learning_rate:  0.0    freeze the model (a round is in play)
                        0.01+  let the model learn (table is idle/empty)
                        -1     OpenCV's automatic rate
        """
        gray = self._prep(game_view)

        # ── 1. MOG2 ──
        # detectShadows makes apply() return 3 values: 0 background,
        # 127 shadow, 255 foreground.  Split them apart rather than
        # thresholding at >0, which would count every shadow as a card.
        raw = self.mog2.apply(gray, learningRate=learning_rate)
        self.shadow_mask = cv2.inRange(raw, 100, 200)
        _, hard = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        self.fg_mask = self._clean(hard)

        # ── 2. Plate diff ──
        if self.plate is not None:
            d = cv2.absdiff(gray, self.plate)
            _, pm = cv2.threshold(d, PLATE_DIFF_THRESH, 255,
                                  cv2.THRESH_BINARY)
            self.plate_mask = self._clean(pm)

        # ── 3. Frame-to-frame motion ──
        # Deliberately NOT cleaned: morphology would erase exactly the
        # small fast movements this is here to catch.
        if self.prev is not None:
            d = cv2.absdiff(gray, self.prev)
            _, mm = cv2.threshold(d, MOTION_DIFF_THRESH, 255,
                                  cv2.THRESH_BINARY)
            self.motion_mask = mm
            self.motion_frac = (cv2.countNonZero(mm) /
                                float(self.w * self.h))
        self.prev = gray
        self.n_updates += 1

    def is_settled(self):
        """True when nothing has moved since the last trusted frame."""
        return (self.prev is not None and
                self.motion_frac < MOTION_QUIET_FRAC)

    def change_mask(self):
        """Union of MOG2 and plate diff, dilated — "anywhere something
        might be".  Union rather than intersection because the two fail
        in opposite directions: MOG2 decays on a stationary card, while
        the plate goes stale if the table shifts.  Either one firing is
        enough to keep a contour alive."""
        if self.plate is None:
            m = self.fg_mask
        else:
            m = cv2.bitwise_or(self.fg_mask, self.plate_mask)
        return cv2.dilate(m, self._k_dilate)

    def reset(self):
        """Forget everything — background model, plate and motion
        history.  Call after the corners are redefined, since every
        stored frame is in the OLD game space."""
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_VAR_THRESHOLD,
            detectShadows=MOG2_SHADOWS)
        self.plate       = None
        self.prev        = None
        self.motion_frac = 0.0
        self.n_updates   = 0

    # ── Debug view ───────────────────────────────────────────────────

    def debug_panel(self, game_view, w, h, status_lines=()):
        """2×2 diagnostic grid sized to exactly replace the game view:

            ┌───────────────┬───────────────┐
            │ warped input  │ MOG2 fg+shadow│
            ├───────────────┼───────────────┤
            │ plate diff    │ motion        │
            └───────────────┴───────────────┘
        """
        hw, hh = w // 2, h // 2

        def tile(img, label, color=(230, 230, 255)):
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            t = cv2.resize(img, (hw, hh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (hw, 26), (18, 18, 30), -1)
            cv2.putText(t, label, (10, 19), font, 0.55, color, 1,
                        cv2.LINE_AA)
            cv2.rectangle(t, (0, 0), (hw - 1, hh - 1), (70, 70, 110), 1)
            return t

        # MOG2 tile: foreground white, shadows dim blue, so you can see
        # at a glance whether a blob is the card or the light it blocks.
        mog_bgr = cv2.cvtColor(self.fg_mask, cv2.COLOR_GRAY2BGR)
        mog_bgr[self.shadow_mask > 0] = (120, 60, 40)

        if self.plate is None:
            plate_tile = np.zeros((hh, hw, 3), np.uint8)
            plate_tile[:] = (28, 28, 40)
            cv2.putText(plate_tile, "no plate captured",
                        (hw // 2 - 100, hh // 2 - 6),
                        font, 0.6, (120, 120, 150), 1, cv2.LINE_AA)
            cv2.putText(plate_tile, "clear the table and press [B]",
                        (hw // 2 - 140, hh // 2 + 20),
                        font, 0.55, (120, 120, 150), 1, cv2.LINE_AA)
            cv2.rectangle(plate_tile, (0, 0), (hw, 26), (18, 18, 30), -1)
            cv2.putText(plate_tile, "PLATE DIFF  (vs empty table)",
                        (10, 19), font, 0.55, (230, 230, 255), 1,
                        cv2.LINE_AA)
            bl = plate_tile
        else:
            bl = tile(self.plate_mask, "PLATE DIFF  (vs empty table)")

        settled = "SETTLED" if self.is_settled() else "MOVING"
        grid = np.vstack([
            np.hstack([tile(game_view, "WARPED INPUT"),
                       tile(mog_bgr,   "MOG2  (white=fg  blue=shadow)")]),
            np.hstack([bl,
                       tile(self.motion_mask,
                            f"MOTION  {self.motion_frac*100:.2f}%  {settled}")]),
        ])

        if grid.shape[0] != h or grid.shape[1] != w:
            grid = cv2.resize(grid, (w, h))

        y = h - 12 - 18 * len(status_lines)
        for line in status_lines:
            cv2.putText(grid, line, (12, y), font, 0.5,
                        (200, 200, 220), 1, cv2.LINE_AA)
            y += 18

        return grid
