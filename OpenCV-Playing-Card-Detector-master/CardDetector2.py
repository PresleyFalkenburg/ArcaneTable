############## Arcane Table — CardDetector2.py (OSC Bridge) ###############
#
# Startup flow:
#   1. Click the 4 corners of the physical GAME SPACE in the camera view,
#      in this order:  TOP-LEFT → TOP-RIGHT → BOTTOM-RIGHT → BOTTOM-LEFT.
#   2. Once 4 corners are placed, OpenCV computes a perspective transform
#      and from then on warps EVERY camera frame to a fixed GAME_W × GAME_H
#      rectangle.  Card detection runs only inside that rectangle.
#   3. Card centers are sent over OSC in game-space pixels — which happen
#      to equal Processing's window pixels — so no further calibration
#      is needed in the Processing sketch.
#
# ──────────────────────────────────────────────────────────────────────
# SLOT TRACKING + IDENTITY DEBOUNCE  (anti-jitter pipeline)
# ──────────────────────────────────────────────────────────────────────
# Each physical contour is associated with a Slot (a stable position-
# based identity).  Within a slot, the rank/suit reading must be the
# consistent classification for COMMIT_DEBOUNCE_S (initial commit) or
# SWAP_DEBOUNCE_S (changing an existing identity) before it actually
# becomes the slot's id.  Brief mis-reads never reach Processing.
#
# ──────────────────────────────────────────────────────────────────────
# TRAINING MODE  (press T while in normal detection mode)
# ──────────────────────────────────────────────────────────────────────
# Walks the user through 13 captures (Ace … King, suits cycling) and
# saves each card's rank/suit glyph as a fresh template into
# Card_Imgs/.  Existing templates are NEVER overwritten — new captures
# get auto-numbered as {Name}_01.jpg, {Name}_02.jpg, etc., so multiple
# training passes only ADD coverage.  Cards.match_card scores against
# the lowest diff across all variants, so each capture only helps.
#
# OSC emitted each frame (paused while training):
#   /card/detected   one per slot WITH a committed id
#   /cards/facedown  flat list of (x,y) for currently-seen slots WITHOUT
#                    a committed id
#   /card/lost       fired when a slot expires
#
# Keys (normal detection):
#   T — Enter training mode
#   N — Clear all slots (start a new round)
#   R — Re-define the 4 game-space corners
#   Q — Quit
#
# Keys (training):
#   SPACE — Capture the current frame's single card for the current step
#   N     — Skip current step
#   ESC   — Cancel / exit training

import cv2
import numpy as np
import time
import os
import sys
import threading

import Cards
import ChangeDetect
import VideoStream

from pythonosc import udp_client
from pythonosc import dispatcher
from pythonosc import osc_server

### ---- CONFIG ---- ###

CAM_W      = 1280
CAM_H      = 720
GAME_W     = 1280     # Warped game-space size — matches Processing window
GAME_H     = 720
FRAME_RATE = 1

OSC_HOST        = "127.0.0.1"
OSC_PORT        = 12000        # we SEND /card/* to Processing here
OSC_LISTEN_PORT = 12001        # we LISTEN for /cap/* from Processing here

# ── Card-contour sensitivity ──────────────────────────────────────
Cards.CARD_MIN_AREA =   8000
Cards.CARD_MAX_AREA = 200000

# ── Slot tracking parameters ──────────────────────────────────────
SLOT_RADIUS_PX     = 80
SLOT_TIMEOUT_S     = 2.0   # raised so a card mid-commit isn't dropped
COMMIT_DEBOUNCE_S  = 1.5   # card must read consistently for 1.5 s before appearing
SWAP_DEBOUNCE_S    = 1.0   # identity change must hold for 1.0 s before swapping
SWAP_GRACE_S       = 2.0     # after first commit, identity can still
                              # change for this long; afterwards FROZEN
                              # for the rest of the round.

# ── Change detection (MOG2 + diff) ────────────────────────────────
# See ChangeDetect.py for why the model is only fed trusted frames and
# only allowed to learn between rounds.
#
# The two flags below let the change masks actually influence detection.
# Both default OFF: run with the [V] debug view first, confirm the masks
# look sane on YOUR table, then turn them on one at a time.
CHANGE_LEARN_RATE   = 0.02   # MOG2 rate while the table is idle/empty
CHANGE_AUTO_PLATE_N = 30     # trusted idle frames before auto-grabbing
                             # the first empty-table plate
CHANGE_FILTER_EDGES = False  # AND the Canny map with the change mask —
                             # kills static table/felt/print edges
CHANGE_GATE_MOTION  = False  # ignore classifications while the scene is
                             # still moving (hand in frame)

# Zoom panel (right side of window)
PANEL_W     = 280
ZOOM_CARD_W = 200
ZOOM_CARD_H = 300
ZOOM_MAX    = 2

CORNER_NAMES = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]

# ── Training walkthrough ──────────────────────────────────────────
# 13 captures, one per rank, suits cycling — gives us full rank
# coverage and 3-4 templates per suit per pass.  Run multiple passes
# for more variants.
TRAIN_SEQUENCE = [
    ("Ace",   "Hearts"),
    ("Two",   "Diamonds"),
    ("Three", "Clubs"),
    ("Four",  "Spades"),
    ("Five",  "Hearts"),
    ("Six",   "Diamonds"),
    ("Seven", "Clubs"),
    ("Eight", "Spades"),
    ("Nine",  "Hearts"),
    ("Ten",   "Diamonds"),
    ("Jack",  "Clubs"),
    ("Queen", "Spades"),
    ("King",  "Hearts"),
]

font = cv2.FONT_HERSHEY_SIMPLEX
freq = cv2.getTickFrequency()
frame_rate_calc = 1


### ---- HELPERS ---- ###

def make_card_id(rank, suit):
    """'King' + 'Hearts' → 'king_of_hearts'.  None for face-down."""
    if rank == "Unknown" or suit == "Unknown":
        return None
    return rank.lower() + "_of_" + suit.lower()


def compute_warp_matrix(corners_list):
    src = np.float32(corners_list)
    dst = np.float32([[0, 0], [GAME_W - 1, 0],
                      [GAME_W - 1, GAME_H - 1], [0, GAME_H - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def draw_corner_selection(image, corners_list):
    out = image.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 92), (15, 15, 25), -1)
    cv2.putText(out, "DEFINE  GAME  SPACE", (20, 36),
                font, 1.0, (255, 220, 80), 2, cv2.LINE_AA)
    if len(corners_list) < 4:
        nxt = CORNER_NAMES[len(corners_list)]
        cv2.putText(out, f"Click corner {len(corners_list)+1}/4  -  {nxt}",
                    (20, 72), font, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(out, "Locked. Switching to game view...",
                    (20, 72), font, 0.7, (120, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(out, "[R] reset   [Q] quit", (w - 260, 36),
                font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    for i, (cx, cy) in enumerate(corners_list):
        cv2.circle(out, (cx, cy), 14, (0, 220, 255), 2)
        cv2.circle(out, (cx, cy), 4,  (0, 220, 255), -1)
        cv2.putText(out, str(i + 1), (cx + 16, cy + 6),
                    font, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
    if len(corners_list) >= 2:
        pts = np.array(corners_list, np.int32)
        cv2.polylines(out, [pts], len(corners_list) == 4,
                      (0, 220, 255), 2)
    return out


def build_zoom_panel(cards_list, fps, n_facedown, n_slots):
    panel = np.zeros((GAME_H, PANEL_W, 3), dtype=np.uint8)
    panel[:] = (25, 25, 35)

    cv2.putText(panel, "CARD ZOOM",   (18, 32),
                font, 0.8, (230, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"FPS {int(fps)}  SL:{n_slots}  FD:{n_facedown}",
                (18, 54),
                font, 0.5, (140, 140, 180), 1, cv2.LINE_AA)
    cv2.line(panel, (14, 62), (PANEL_W - 14, 62), (80, 80, 120), 1)

    if not cards_list:
        cv2.putText(panel, "(no cards)", (24, 110),
                    font, 0.6, (120, 120, 140), 1, cv2.LINE_AA)
        return panel

    y = 74
    shown = 0
    for card in cards_list:
        if shown >= ZOOM_MAX:                  break
        if card.warp is None or len(card.warp) == 0: continue
        if y + ZOOM_CARD_H + 60 > GAME_H:      break

        warp_bgr = cv2.cvtColor(card.warp, cv2.COLOR_GRAY2BGR)
        x0 = (PANEL_W - ZOOM_CARD_W) // 2
        panel[y:y + ZOOM_CARD_H, x0:x0 + ZOOM_CARD_W] = warp_bgr

        is_unknown = (card.best_rank_match == "Unknown" or
                      card.best_suit_match == "Unknown")
        border = (80, 80, 255) if is_unknown else (100, 230, 120)
        cv2.rectangle(panel,
                      (x0 - 2, y - 2),
                      (x0 + ZOOM_CARD_W + 2, y + ZOOM_CARD_H + 2),
                      border, 2)

        if is_unknown:
            label = "FACE-DOWN / UNREAD"
        else:
            label = f"{card.best_rank_match} of {card.best_suit_match}"
        cv2.putText(panel, label, (x0, y + ZOOM_CARD_H + 22),
                    font, 0.55, border, 1, cv2.LINE_AA)

        info = f"rank.diff={card.rank_diff}  suit.diff={card.suit_diff}"
        cv2.putText(panel, info, (x0, y + ZOOM_CARD_H + 42),
                    font, 0.42, (180, 180, 200), 1, cv2.LINE_AA)

        y += ZOOM_CARD_H + 60
        shown += 1

    return panel


### ---- SLOT TRACKER ---- ###

class Slot:
    __slots__ = ("x", "y",
                 "committed_id", "candidate_id", "candidate_since",
                 "committed_at",
                 "last_seen", "seen_this_frame")

    def __init__(self, x, y, t_now):
        self.x = x
        self.y = y
        self.committed_id    = None
        self.candidate_id    = None
        self.candidate_since = 0.0
        self.committed_at    = 0.0    # time of first commit (for grace window)
        self.last_seen       = t_now
        self.seen_this_frame = False


slots = []


def _commit(slot, new_id, t_now):
    """Set slot.committed_id to new_id.  If any other slot also held
    new_id, strip it from that slot first (only one slot can broadcast
    a given id at a time)."""
    for other in slots:
        if other is not slot and other.committed_id == new_id:
            other.committed_id    = None
            other.candidate_id    = None
            other.candidate_since = 0.0
            other.committed_at    = 0.0
    slot.committed_id    = new_id
    slot.candidate_id    = None
    slot.candidate_since = 0.0
    slot.committed_at    = t_now


def update_slot(slot, det_id, x, y, t_now):
    slot.x = x
    slot.y = y
    slot.last_seen       = t_now
    slot.seen_this_frame = True

    if det_id is None:
        return

    if slot.committed_id == det_id:
        slot.candidate_id    = None
        slot.candidate_since = 0.0
        return

    # ── Identity freeze ──
    # Once a slot has been committed for SWAP_GRACE_S, its identity is
    # final for the remainder of the round.  Late re-classifications
    # (the "card flop" failure mode) are silently ignored.
    if (slot.committed_id is not None
            and (t_now - slot.committed_at) > SWAP_GRACE_S):
        return

    debounce = COMMIT_DEBOUNCE_S if slot.committed_id is None else SWAP_DEBOUNCE_S

    if slot.candidate_id == det_id:
        if t_now - slot.candidate_since >= debounce:
            old = slot.committed_id
            _commit(slot, det_id, t_now)
            if old is None:
                print(f"[COMMIT]  {det_id}  ({int(x)},{int(y)})")
            else:
                print(f"[SWAP  ]  {old}  →  {det_id}")
    else:
        slot.candidate_id    = det_id
        slot.candidate_since = t_now


def find_or_create_slot(x, y, claimed, t_now):
    best = None
    best_d2 = SLOT_RADIUS_PX * SLOT_RADIUS_PX
    for s in slots:
        if s in claimed:
            continue
        d2 = (s.x - x) ** 2 + (s.y - y) ** 2
        if d2 < best_d2:
            best, best_d2 = s, d2
    if best is None:
        best = Slot(x, y, t_now)
        slots.append(best)
    return best


def expire_slots(t_now, osc_client):
    global slots
    survivors = []
    for s in slots:
        if t_now - s.last_seen <= SLOT_TIMEOUT_S:
            survivors.append(s)
        elif s.committed_id is not None:
            osc_client.send_message("/card/lost", [s.committed_id])
            print(f"[EXPIRE] {s.committed_id}")
    slots = survivors


def clear_slots(osc_client):
    global slots
    for s in slots:
        if s.committed_id is not None:
            osc_client.send_message("/card/lost", [s.committed_id])
    slots = []
    print("[ROUND] cleared all slots")


### ---- TRAINING MODE ---- ###

class TrainingState:
    """Drives a guided walkthrough through TRAIN_SEQUENCE.  On each
    SPACE the current frame's single visible card is captured into
    Card_Imgs/ as a fresh template variant."""

    def __init__(self):
        self.step           = 0
        self.captures_saved = 0     # per this session
        self.flash_until    = 0.0   # ts to keep showing "captured!" feedback

    def is_done(self):
        return self.step >= len(TRAIN_SEQUENCE)

    def current(self):
        return None if self.is_done() else TRAIN_SEQUENCE[self.step]


def draw_training_overlay(view, training, cards, t_now):
    """Heads-up display for training mode.  Replaces the normal HUD."""
    h, w = view.shape[:2]

    cv2.rectangle(view, (0, 0), (w, 130), (15, 15, 30), -1)
    cv2.putText(view, "TRAINING MODE", (20, 36),
                font, 1.0, (255, 220, 80), 2, cv2.LINE_AA)
    cv2.putText(view, "[ESC] cancel    [N] skip step",
                (w - 320, 36),
                font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    if training.is_done():
        cv2.putText(view,
                    f"Pass complete!  Saved {training.captures_saved} captures.",
                    (20, 74), font, 0.8, (120, 220, 120), 2, cv2.LINE_AA)
        cv2.putText(view,
                    "Templates reloaded.  Press T for another pass, ESC to exit.",
                    (20, 104),
                    font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        return

    rank, suit = training.current()
    cv2.putText(view,
                f"Step {training.step+1}/{len(TRAIN_SEQUENCE)}  -  "
                f"Place  {rank.upper()} of {suit.upper()}",
                (20, 74),
                font, 0.8, (0, 220, 255), 2, cv2.LINE_AA)

    valid = [c for c in cards
             if len(c.rank_img) > 0 and len(c.suit_img) > 0]

    if t_now < training.flash_until:
        msg, color = "  CAPTURED!", (120, 220, 120)
    elif len(valid) == 0:
        msg, color = "(no card with readable glyph visible)", (180, 180, 200)
    elif len(valid) == 1:
        msg, color = "Press SPACE to capture this card", (120, 220, 120)
    else:
        msg, color = (f"{len(valid)} cards visible -- show only one",
                      (100, 100, 255))
    cv2.putText(view, msg, (20, 110), font, 0.65, color, 2, cv2.LINE_AA)

    # Highlight the single capturable card so the user sees what they're locking in
    if len(valid) == 1:
        c = valid[0]
        cx, cy = int(c.center[0]), int(c.center[1])
        cv2.circle(view, (cx, cy), 70, (120, 220, 120), 4)


def capture_training(training, cards, card_imgs_dir, t_now):
    """Save the single visible card's rank+suit glyphs as new templates
    for the current step's labels."""
    valid = [c for c in cards
             if len(c.rank_img) > 0 and len(c.suit_img) > 0]
    if len(valid) != 1:
        if len(valid) == 0:
            print("[TRAIN] no card visible — place a card and try again.")
        else:
            print(f"[TRAIN] {len(valid)} cards visible — show only one.")
        return False

    rank, suit = training.current()
    card = valid[0]

    rank_path = Cards.next_template_path(card_imgs_dir, rank)
    suit_path = Cards.next_template_path(card_imgs_dir, suit)
    cv2.imwrite(rank_path, card.rank_img)
    cv2.imwrite(suit_path, card.suit_img)
    training.captures_saved += 2
    training.flash_until = t_now + 0.6
    print(f"[TRAIN] {training.step+1}/{len(TRAIN_SEQUENCE)}  saved  "
          f"{os.path.basename(rank_path)}  +  {os.path.basename(suit_path)}")
    training.step += 1
    return True


### ---- INIT ---- ###

osc_client = udp_client.SimpleUDPClient(OSC_HOST, OSC_PORT)
print(f"[OSC] Sending to {OSC_HOST}:{OSC_PORT}")

# ── OSC server: listen for control messages from Processing ──────
#
#  /cap/dark, /cap/light    : stealth-mode capture window signalling
#  /detect/resume           : start running card detection
#  /detect/pause            : stop running card detection (default!)
#
# detection_enabled defaults to False so on a fresh Python boot we
# don't classify a single contour until Processing tells us to.
# Processing flips it to True the first time the game enters an
# active-play state (DEALING / PLAYER_TURN / DEALER_TURN) and back
# to False on RESOLVED or R-reset.
stealth_dark        = False
stealth_last_msg_ts = 0.0
detection_enabled   = False

def _on_cap_dark(addr, *args):
    global stealth_dark, stealth_last_msg_ts
    stealth_dark        = True
    stealth_last_msg_ts = time.time()

def _on_cap_light(addr, *args):
    global stealth_dark, stealth_last_msg_ts
    stealth_dark        = False
    stealth_last_msg_ts = time.time()

def _on_detect_resume(addr, *args):
    global detection_enabled
    if not detection_enabled:
        print("[DETECT] resumed by Processing — running pipeline.")
    detection_enabled = True

def _on_detect_pause(addr, *args):
    global detection_enabled
    if detection_enabled:
        print("[DETECT] paused by Processing — clearing slots.")
    detection_enabled = False
    clear_slots(osc_client)

_disp = dispatcher.Dispatcher()
_disp.map("/cap/dark",       _on_cap_dark)
_disp.map("/cap/light",      _on_cap_light)
_disp.map("/detect/resume",  _on_detect_resume)
_disp.map("/detect/pause",   _on_detect_pause)
_osc_server = osc_server.ThreadingOSCUDPServer(
    (OSC_HOST, OSC_LISTEN_PORT), _disp)
threading.Thread(target=_osc_server.serve_forever, daemon=True).start()
print(f"[OSC] Listening on {OSC_LISTEN_PORT} for /cap/* and /detect/* from Processing.")

videostream = VideoStream.VideoStream((CAM_W, CAM_H), FRAME_RATE, 2, 0).start()

# Wait for the camera to actually produce a frame.  cv2.VideoCapture
# returns silently even when the device can't be opened (e.g. nothing
# plugged in, wrong src index, camera in use by another app), so we
# verify here with a clear error rather than crashing later on
# image.copy() inside draw_corner_selection.
_warmup_deadline = time.time() + 5.0
while videostream.read() is None and time.time() < _warmup_deadline:
    time.sleep(0.05)

if videostream.read() is None:
    print("[ERROR] Camera produced no frames in 5 s.")
    print("        Check:  (1) a USB camera is plugged in,")
    print("                (2) no other app is using it (Zoom, OBS, Teams, browser tab),")
    print("                (3) the camera src index is correct — try changing the")
    print("                    last argument of VideoStream(...) from 0 to 1, 2, ...")
    videostream.stop()
    sys.exit(1)
print("[CAM] First frame received — entering main loop.")

path           = os.path.dirname(os.path.abspath(__file__))
card_imgs_dir  = os.path.join(path, "Card_Imgs")
train_ranks    = Cards.load_ranks(card_imgs_dir + os.sep)
train_suits    = Cards.load_suits(card_imgs_dir + os.sep)

n_rank_var = sum(len(t.imgs) for t in train_ranks)
n_suit_var = sum(len(t.imgs) for t in train_suits)
print(f"[INIT] loaded {n_rank_var} rank templates "
      f"+ {n_suit_var} suit templates from {card_imgs_dir}")

WINDOW_NAME = "Arcane Table  -  Game Space  +  Card Zoom"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, GAME_W + PANEL_W, GAME_H)

corners  = []
H_warp   = None
training = None     # type: TrainingState | None

change     = ChangeDetect.ChangeMonitor(GAME_W, GAME_H)
change_view = False   # [V] — swap the game view for the 2x2 diagnostic grid


def on_mouse(event, x, y, flags, param):
    global corners
    if H_warp is not None:
        return
    if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
        corners.append((x, y))
        print(f"[CORNERS] {len(corners)}/4  ({CORNER_NAMES[len(corners)-1]})"
              f"  -> ({x},{y})")


cv2.setMouseCallback(WINDOW_NAME, on_mouse)

print("[ARCANE] Click 4 corners of the game space in the camera view.")
print("         Order: TOP-LEFT  ->  TOP-RIGHT  ->  BOTTOM-RIGHT  ->  BOTTOM-LEFT")

### ---- MAIN LOOP ---- ###

cam_quit = 0

while cam_quit == 0:

    image = videostream.read()
    # Defensive: a USB camera can intermittently hand back None
    # (driver hiccup, unplugged mid-run).  Skip this frame rather than
    # crashing inside any of the OpenCV calls below.
    if image is None:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cam_quit = 1
        continue
    t1 = cv2.getTickCount()
    t_now = time.time()

    # ── PHASE 1 — Corner selection ──────────────────────────────────
    if H_warp is None:
        display = draw_corner_selection(image, corners)
        cv2.imshow(WINDOW_NAME, display)

        if len(corners) == 4:
            H_warp = compute_warp_matrix(corners)
            print(f"[CORNERS] locked — warping camera -> {GAME_W}x{GAME_H}")

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            corners.clear()
            H_warp = None
            print("[CORNERS] reset — click 4 corners again.")
        elif key == ord('q'):
            cam_quit = 1
        continue

    # ── PHASE 2 — Detection on warped game space ────────────────────
    game_view = cv2.warpPerspective(image, H_warp, (GAME_W, GAME_H))

    # ── Master detection gate ─────────────────────────────
    # Detection runs ONLY when Processing tells us to (i.e. while a
    # round is actually in play) OR when we're capturing training
    # samples.  Default is paused so silhouettes between rounds can't
    # feed back into the tracker.
    detection_active = (training is not None) or detection_enabled

    # Hoisted out of the gate below: the change monitor needs it too.
    stealth_active = (t_now - stealth_last_msg_ts) < 1.0

    if not detection_active:
        process_detection = False
        stealth_status    = "PAUSED"
    elif training is not None:
        process_detection = True
        stealth_status    = "TRAIN"
    else:
        # Decide whether this frame's classifications can be trusted to
        # update slot identities.  Stealth mode only trusts dark frames.
        if stealth_active:
            process_detection = stealth_dark
            stealth_status    = "DARK" if stealth_dark else "bright(skip)"
        else:
            process_detection = True
            stealth_status    = "off"

    # ── Change monitoring (MOG2 + diffs) ────────────────────────────
    # Only feed frames that are comparable to the previous one.  Under
    # stealth that means the dark dip only — otherwise the projector's
    # own bright/dark cycle reads as the entire table changing.
    #
    # Learning is allowed ONLY while no round is in play.  Between
    # rounds the table is empty or being cleared, which is exactly the
    # background we want; once cards are down we freeze at 0.0 so MOG2
    # cannot quietly absorb a card that is sitting still.
    trust_frame = (not stealth_active) or stealth_dark
    if trust_frame:
        table_idle = not detection_enabled
        change.update(game_view,
                      CHANGE_LEARN_RATE if table_idle else 0.0)
        # First plate of the session: after the model has seen enough
        # idle frames, assume what it is looking at is the empty table.
        if (not change.has_plate() and table_idle
                and change.n_updates >= CHANGE_AUTO_PLATE_N):
            change.capture_plate(game_view)
            print("[CHANGE] auto-captured empty-table plate "
                  f"after {change.n_updates} idle frames "
                  "([B] to re-take)")

    cards      = []
    detections = []

    for s in slots:
        s.seen_this_frame = False

    # Skip the entire detection pipeline while paused.  Slots are
    # already empty (cleared on /detect/pause), so the OSC emit block
    # below has nothing to send.
    if detection_active:
        pre_proc = Cards.preprocess_image(game_view)

        # Optional: throw away every edge that isn't inside something
        # that changed.  Static table print, felt weave and projected
        # decoration all vanish; only edges belonging to objects that
        # arrived after the plate was taken survive.
        if CHANGE_FILTER_EDGES and change.n_updates > 0:
            pre_proc = cv2.bitwise_and(pre_proc, change.change_mask())

        cnts_sort, cnt_is_card = Cards.find_cards(pre_proc)

        if len(cnts_sort) != 0:
            for i in range(len(cnts_sort)):
                if cnt_is_card[i] != 1:
                    continue
                cnt = cnts_sort[i]

                if process_detection:
                    # Full pipeline — classify rank + suit
                    card = Cards.preprocess_card(cnt, game_view)
                    card.best_rank_match, card.best_suit_match, \
                        card.rank_diff, card.suit_diff = Cards.match_card(
                            card, train_ranks, train_suits)
                    det_id = make_card_id(card.best_rank_match,
                                          card.best_suit_match)
                    cx = float(card.center[0])
                    cy = float(card.center[1])
                    game_view = Cards.draw_results(game_view, card)
                    cards.append(card)
                else:
                    # Position-only — extract centroid without classifying
                    M = cv2.moments(cnt)
                    if M["m00"] == 0:
                        continue
                    cx     = M["m10"] / M["m00"]
                    cy     = M["m01"] / M["m00"]
                    det_id = None

                detections.append((det_id, cx, cy))

            if cards:
                cv2.drawContours(game_view, [c.contour for c in cards],
                                 -1, (255, 0, 0), 2)

        # Optional: while the scene is still moving (a hand reaching
        # in, a card being slid into place) keep tracking POSITIONS but
        # discard this frame's identities.  det_id=None already means
        # "position only" to update_slot, so nothing else has to change.
        if (CHANGE_GATE_MOTION and training is None
                and not change.is_settled()):
            detections = [(None, cx, cy) for (_, cx, cy) in detections]

        # Match detections to slots
        claimed = set()
        for (det_id, cx, cy) in detections:
            slot = find_or_create_slot(cx, cy, claimed, t_now)
            claimed.add(slot)
            update_slot(slot, det_id, cx, cy, t_now)

    # Slot expiry runs every frame so dead cards drop out predictably.
    expire_slots(t_now, osc_client)

    # ── Emit OSC (paused while training OR while detection is off) ──
    # Face-down emit uses last_seen recency rather than seen_this_frame
    # so a slot that was last updated in the previous dark window still
    # appears as face-down on the projector during the bright window.
    facedown_flat = []
    FD_RECENT_S   = 0.4
    if training is None and detection_enabled:
        for s in slots:
            if s.committed_id is not None:
                osc_client.send_message("/card/detected",
                                        [s.committed_id, s.x, s.y])
            elif (t_now - s.last_seen) < FD_RECENT_S:
                facedown_flat.extend([s.x, s.y])
        osc_client.send_message("/cards/facedown", facedown_flat)

    # ── HUD / overlay ───────────────────────────────────────────────
    if training is not None:
        draw_training_overlay(game_view, training, cards, t_now)
    else:
        cv2.putText(game_view, f"FPS: {int(frame_rate_calc)}", (10, 26),
                    font, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(game_view,
                    f"GAME SPACE  {GAME_W}x{GAME_H}   "
                    f"slots:{len(slots)}   "
                    f"templates:R{n_rank_var}/S{n_suit_var}   "
                    f"stealth:{stealth_status}",
                    (10, 52),
                    font, 0.55, (255, 220, 80), 1, cv2.LINE_AA)

        cv2.putText(game_view,
                    f"change  motion:{change.motion_frac*100:.2f}%  "
                    f"{'settled' if change.is_settled() else 'MOVING'}   "
                    f"plate:{'yes' if change.has_plate() else 'NO'}   "
                    f"bg:{'learning' if not detection_enabled else 'frozen'}   "
                    f"filter:{'on' if CHANGE_FILTER_EDGES else 'off'}  "
                    f"gate:{'on' if CHANGE_GATE_MOTION else 'off'}",
                    (10, 76),
                    font, 0.5, (160, 220, 255), 1, cv2.LINE_AA)

        cv2.line(game_view, (0, GAME_H // 2), (GAME_W, GAME_H // 2),
                 (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(game_view, "DEALER ZONE", (10, GAME_H // 2 - 8),
                    font, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(game_view, "PLAYER ZONE", (10, GAME_H // 2 + 24),
                    font, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        # Slot overlay
        for s in slots:
            color = (100, 230, 120) if s.committed_id else (100, 100, 255)
            cv2.circle(game_view, (int(s.x), int(s.y)), 8, color, 2)
            if s.committed_id is not None:
                label = s.committed_id
            elif s.candidate_id is not None:
                elapsed = max(0.0, t_now - s.candidate_since)
                need    = COMMIT_DEBOUNCE_S
                label   = f"? {s.candidate_id}  {elapsed:.2f}/{need:.2f}s"
            else:
                label   = "?"
            cv2.putText(game_view, label,
                        (int(s.x) - 60, int(s.y) - 70),
                        font, 0.5, color, 1, cv2.LINE_AA)

        cv2.putText(game_view,
                    "[T] train  [N] new round  [R] redefine corners  "
                    "[V] change view  [B] set empty-table plate  [Q] quit",
                    (10, GAME_H - 12),
                    font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # ── PAUSED banner — big, obvious, centered ──
        if not detection_enabled:
            overlay = game_view.copy()
            cv2.rectangle(overlay,
                          (GAME_W // 2 - 320, GAME_H // 2 - 50),
                          (GAME_W // 2 + 320, GAME_H // 2 + 50),
                          (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, game_view, 0.45, 0, game_view)
            cv2.rectangle(game_view,
                          (GAME_W // 2 - 320, GAME_H // 2 - 50),
                          (GAME_W // 2 + 320, GAME_H // 2 + 50),
                          (80, 80, 255), 2)
            cv2.putText(game_view, "DETECTION PAUSED",
                        (GAME_W // 2 - 200, GAME_H // 2 - 8),
                        font, 1.0, (200, 200, 255), 2, cv2.LINE_AA)
            cv2.putText(game_view, "Press D in Processing to deal a new round",
                        (GAME_W // 2 - 280, GAME_H // 2 + 28),
                        font, 0.55, (180, 180, 220), 1, cv2.LINE_AA)

    # ── Compose: main pane + zoom panel ─────────────────────────────
    if change_view:
        main_pane = change.debug_panel(
            game_view, GAME_W, GAME_H,
            status_lines=(
                f"trusted frames:{change.n_updates}   "
                f"bg:{'learning' if not detection_enabled else 'frozen (round in play)'}   "
                f"stealth:{stealth_status}",
                f"edge filter:{'ON' if CHANGE_FILTER_EDGES else 'off'}   "
                f"motion gate:{'ON' if CHANGE_GATE_MOTION else 'off'}   "
                f"[B] re-take plate   [V] back to game view",
            ))
    else:
        main_pane = game_view

    panel  = build_zoom_panel(cards, frame_rate_calc,
                              len(facedown_flat) // 2, len(slots))
    canvas = np.hstack([main_pane, panel])
    cv2.imshow(WINDOW_NAME, canvas)

    t2 = cv2.getTickCount()
    frame_rate_calc = freq / (t2 - t1)

    # ── Key handling ────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if training is not None:
        # ─ TRAINING-MODE KEYS ─
        if key == 27:                                 # ESC
            if training.captures_saved > 0:
                train_ranks = Cards.load_ranks(card_imgs_dir + os.sep)
                train_suits = Cards.load_suits(card_imgs_dir + os.sep)
                n_rank_var = sum(len(t.imgs) for t in train_ranks)
                n_suit_var = sum(len(t.imgs) for t in train_suits)
                print(f"[TRAIN] exited — reloaded "
                      f"{n_rank_var} rank + {n_suit_var} suit templates.")
            else:
                print("[TRAIN] exited (no captures saved).")
            training = None
        elif key == ord('q'):
            training = None
            cam_quit = 1
        elif key == ord(' ') and not training.is_done():
            if capture_training(training, cards, card_imgs_dir, t_now):
                if training.is_done():
                    # Reload everything so new templates take effect now
                    train_ranks = Cards.load_ranks(card_imgs_dir + os.sep)
                    train_suits = Cards.load_suits(card_imgs_dir + os.sep)
                    n_rank_var = sum(len(t.imgs) for t in train_ranks)
                    n_suit_var = sum(len(t.imgs) for t in train_suits)
                    print(f"[TRAIN] pass complete — reloaded "
                          f"{n_rank_var} rank + {n_suit_var} suit templates.")
        elif key == ord('n') and not training.is_done():
            print(f"[TRAIN] skipped step {training.step+1}.")
            training.step += 1
        elif key == ord('t') and training.is_done():
            # Start another pass without leaving training
            training = TrainingState()
            print("[TRAIN] new pass started.")
    else:
        # ─ NORMAL-MODE KEYS ─
        if key == ord("q"):
            clear_slots(osc_client)
            cam_quit = 1
        elif key == ord("r"):
            clear_slots(osc_client)
            corners.clear()
            H_warp = None
            # Every frame the monitor has stored is in the OLD game
            # space — keeping them would diff two different rectangles.
            change.reset()
            print("[CORNERS] redefine mode — click 4 corners again.")
        elif key == ord("n"):
            clear_slots(osc_client)
        elif key == ord("t"):
            training = TrainingState()
            print("[TRAIN] entered training mode.")
        elif key == ord("v"):
            change_view = not change_view
            print(f"[CHANGE] {'change' if change_view else 'game'} view")
        elif key == ord("b"):
            change.capture_plate(game_view)
            print("[CHANGE] empty-table plate captured from this frame.")

cv2.destroyAllWindows()
videostream.stop()
