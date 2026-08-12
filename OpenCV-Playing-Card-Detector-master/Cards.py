############## Playing Card Detector Functions  (V2 — Canny + contour-split) #############
#
# Pipeline closely follows dofire/OpenCV-Playing-Card-Detection, layered
# on top of EdjeElectronics' original API so CardDetector2.py does not
# have to change.
#
# Why the rewrite:
#   • Canny edge detection (instead of binary threshold) is much more
#     robust to lighting variation and low-contrast tabletops.
#   • Rank/suit are isolated by finding the TWO LARGEST CONTOURS in the
#     card-corner crop — adapts to where the glyph actually sits rather
#     than trusting fixed pixel rows.  Helps when the card is slightly
#     mis-warped or has unusual margins.
#   • 4-corner ordering uses the "sort-by-x-then-by-y" trick so diamond-
#     oriented and rotated cards still flatten correctly.
#
# Match step is unchanged (pixel absdiff vs. Card_Imgs/*.jpg), so the
# existing EdjeElectronics training set still works.

import os
import glob
import numpy as np
import cv2

### Constants ###

# (Adaptive background threshold from V1 is no longer used — Canny is
# robust enough to skip it.)

# Glyph template size (must match files in Card_Imgs/)
RANK_WIDTH  = 70
RANK_HEIGHT = 125
SUIT_WIDTH  = 70
SUIT_HEIGHT = 100

# Diff thresholds are no longer used to gate matching — match_card always
# returns the closest template.  These constants are kept only for any
# external code that still reads them.
RANK_DIFF_MAX = 999_999
SUIT_DIFF_MAX = 999_999

# Minimum glyph contour area inside the upscaled corner crop.  If neither
# of the top-2 contours clears this, we assume the card has no real glyph
# (face-down / blank) and leave the rank/suit images empty so match_card
# returns Unknown instead of guessing.
MIN_GLYPH_AREA = 80

# Card area filter on the dilated edge map (CardDetector2.py overrides
# these at runtime, so we keep generous defaults).
CARD_MAX_AREA = 200000
CARD_MIN_AREA =   8000

# Where on the warped 200×300 card the rank/suit corner lives
CORNER_X1, CORNER_X2 =   1,  38
CORNER_Y1, CORNER_Y2 =   5, 110

# Threshold for converting the upscaled corner to a clean binary glyph
CORNER_BIN_THRESH = 170

font = cv2.FONT_HERSHEY_SIMPLEX


### Structures (compatible with V1) ###

class Query_card:
    """Camera-side card record. CardDetector2.py reads .center, .warp,
    .rank_img, .suit_img, .best_rank_match, .best_suit_match, .rank_diff,
    .suit_diff, .contour, .corner_pts."""

    def __init__(self):
        self.contour = []
        self.width, self.height = 0, 0
        self.corner_pts = []
        self.center = []
        self.warp = []                # 200×300 grayscale flatten
        self.rank_img = []            # 70×125 binary glyph
        self.suit_img = []            # 70×100 binary glyph
        self.best_rank_match = "Unknown"
        self.best_suit_match = "Unknown"
        self.rank_diff = 0
        self.suit_diff = 0


class Train_ranks:
    """One rank class (e.g. "Ace") with one or more captured templates.
    `imgs` is a list of grayscale images.  match_card scores against the
    minimum diff over all variants — every captured-from-life template
    just gets appended."""
    def __init__(self):
        self.imgs = []
        self.name = "Placeholder"


class Train_suits:
    """One suit class (e.g. "Hearts") with one or more captured templates."""
    def __init__(self):
        self.imgs = []
        self.name = "Placeholder"


### Loaders — supports multiple variants per class ###

def _load_template_variants(filepath, name):
    """Loads every Card_Imgs/{name}.jpg AND Card_Imgs/{name}_*.jpg in
    sorted order.  Returns a list of grayscale images.  Empty list if
    none exist for this class."""
    paths = []
    base = os.path.join(filepath, name + ".jpg")
    if os.path.exists(base):
        paths.append(base)
    paths.extend(sorted(glob.glob(os.path.join(filepath, name + "_*.jpg"))))

    imgs = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            imgs.append(img)
    return imgs


def load_ranks(filepath):
    """Loads every rank template (incl. captured-from-life variants)
    from filepath.  Each Train_ranks holds a list of images for that
    rank — match_card uses the closest-matching variant."""
    train = []
    for Rank in ['Ace','Two','Three','Four','Five','Six','Seven',
                 'Eight','Nine','Ten','Jack','Queen','King']:
        tr = Train_ranks()
        tr.name = Rank
        tr.imgs = _load_template_variants(filepath, Rank)
        train.append(tr)
    return train


def load_suits(filepath):
    """Loads every suit template (incl. captured-from-life variants)."""
    train = []
    for Suit in ['Spades','Diamonds','Clubs','Hearts']:
        ts = Train_suits()
        ts.name = Suit
        ts.imgs = _load_template_variants(filepath, Suit)
        train.append(ts)
    return train


def next_template_path(card_imgs_dir, name):
    """Returns a fresh, never-yet-used filepath for saving a captured
    template named `name` (e.g. "Ace" or "Hearts") into card_imgs_dir.

    If {name}.jpg doesn't exist yet, that path is returned first
    (back-fills the slot a vanilla install starts with).  Otherwise the
    first unused {name}_NN.jpg with a 2-digit suffix is returned."""
    base = os.path.join(card_imgs_dir, name + ".jpg")
    if not os.path.exists(base):
        return base
    n = 1
    while True:
        p = os.path.join(card_imgs_dir, f"{name}_{n:02d}.jpg")
        if not os.path.exists(p):
            return p
        n += 1


### Pipeline ###

def preprocess_image(image):
    """Edge map of the camera frame — input to find_cards()."""
    gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 42, 89)
    return cv2.dilate(canny, np.ones((2, 2), np.uint8), iterations=2)


def find_cards(edge_image):
    """Returns (cnts_sort, cnt_is_card) — same shape as V1.
    A contour qualifies if it has 4 corners and area in
    [CARD_MIN_AREA, CARD_MAX_AREA]."""
    cnts, _ = cv2.findContours(edge_image,
                               cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if len(cnts) == 0:
        return [], []

    # Sort by area, biggest first
    order     = sorted(range(len(cnts)),
                       key=lambda i: cv2.contourArea(cnts[i]),
                       reverse=True)
    cnts_sort = [cnts[i] for i in order]
    cnt_is_card = np.zeros(len(cnts_sort), dtype=int)

    for i, cnt in enumerate(cnts_sort):
        size = cv2.contourArea(cnt)
        if size < CARD_MIN_AREA or size > CARD_MAX_AREA:
            continue
        peri    = cv2.arcLength(cnt, True)
        approx  = cv2.approxPolyDP(cnt, 0.01 * peri, True)
        if len(approx) == 4:
            cnt_is_card[i] = 1

    return cnts_sort, cnt_is_card


def _order_corners(approx):
    """Order 4 approxPolyDP corners as [TL, BL, BR, TR].
    Robust to rotation / diamond orientation: split by x first
    (left half / right half), then sort each half by y."""
    pts      = [p[0].tolist() for p in approx]              # 4 × [x, y]
    sorted_x = sorted(pts, key=lambda p: p[0])
    left     = sorted(sorted_x[:2], key=lambda p: p[1])             # TL, BL
    right    = sorted(sorted_x[2:], key=lambda p: p[1], reverse=True)  # BR, TR
    return left + right


def _flatten_card(image, ordered, w_out=200, h_out=300):
    """Perspective warp of an ordered quad → a fixed rect."""
    src = np.float32(ordered)
    dst = np.float32([[0, 0], [0, h_out], [w_out, h_out], [w_out, 0]])
    M   = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (w_out, h_out))


def _gray2bin(gray, thresh=CORNER_BIN_THRESH):
    """Binary threshold (white background → 255, dark glyph → 0).
    Uses Otsu so it auto-adapts to the corner's actual histogram —
    avoids the fixed-threshold failure mode under dim / unusual lighting.
    `thresh` is kept as a fallback if Otsu degenerates."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # If Otsu picked a degenerate threshold (all-black or all-white
    # output) fall back to the fixed value.
    nonzero = cv2.countNonZero(b)
    total   = b.shape[0] * b.shape[1]
    if nonzero < total * 0.05 or nonzero > total * 0.95:
        _, b = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return b


def preprocess_card(contour, image):
    """Build a Query_card from a single card contour in the camera frame."""

    qCard = Query_card()
    qCard.contour = contour

    peri   = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.01 * peri, True)

    # Defensive: bail gracefully if the simplification didn't give us 4 pts
    if len(approx) != 4:
        x, y, w, h = cv2.boundingRect(contour)
        qCard.center = [int(x + w / 2), int(y + h / 2)]
        qCard.width, qCard.height = w, h
        return qCard

    qCard.corner_pts = np.float32(approx)
    x, y, w, h = cv2.boundingRect(contour)
    qCard.width, qCard.height = w, h

    # Card center = mean of the 4 approx corners
    avg = np.mean(approx.reshape(-1, 2), axis=0)
    qCard.center = [int(avg[0]), int(avg[1])]

    # ── Robust corner ordering → flatten ────────────────────────────
    ordered    = _order_corners(approx)
    warp_color = _flatten_card(image, ordered, 200, 300)
    qCard.warp = cv2.cvtColor(warp_color, cv2.COLOR_BGR2GRAY)

    # ── Corner snip → high-contrast binary + edge map ───────────────
    corner = warp_color[CORNER_Y1:CORNER_Y2, CORNER_X1:CORNER_X2]
    if corner.size == 0:
        return qCard
    corner = cv2.resize(corner, (0, 0), fx=4, fy=4)

    gray      = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
    bin_img   = _gray2bin(gray)                    # 0 = ink, 255 = paper
    bilateral = cv2.bilateralFilter(bin_img, 11, 174, 17)
    edges     = cv2.Canny(bilateral, 40, 24)
    edges     = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(edges,
                               cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if len(cnts) < 2:
        # Couldn't find two distinct glyphs → leave as Unknown.
        return qCard

    # Top-2 contours by area, then top-to-bottom on the card
    top2 = sorted(cnts, key=cv2.contourArea, reverse=True)[:2]

    # Sanity check: if neither top contour is big enough to plausibly be a
    # printed glyph, this is most likely a face-down card whose back
    # pattern produced spurious tiny contours.  Leave rank/suit empty so
    # match_card returns Unknown.
    if cv2.contourArea(top2[0]) < MIN_GLYPH_AREA:
        return qCard

    top2 = sorted(top2, key=lambda c: cv2.boundingRect(c)[1])

    for i, cnt in enumerate(top2):
        bx, by, bw, bh = cv2.boundingRect(cnt)
        crop = bin_img[by:by + bh, bx:bx + bw]
        if crop.size == 0:
            continue
        if i == 0:                                       # rank (top)
            crop = cv2.resize(crop, (RANK_WIDTH, RANK_HEIGHT))
            qCard.rank_img = cv2.bitwise_not(crop)       # glyph white on black
        else:                                            # suit (bottom)
            crop = cv2.resize(crop, (SUIT_WIDTH, SUIT_HEIGHT))
            qCard.suit_img = cv2.bitwise_not(crop)

    return qCard


def match_card(qCard, train_ranks, train_suits):
    """Pixel-diff template match against Card_Imgs/.

    For each class (rank or suit) we score against EVERY training
    variant of that class and keep the lowest diff.  The closest class
    wins — no diff-score gate, every extracted glyph gets a name.
    Genuine face-down cards still come back as Unknown because
    preprocess_card leaves rank_img / suit_img empty for them."""

    best_rank_diff = 10**9
    best_suit_diff = 10**9
    best_rank_name = "Unknown"
    best_suit_name = "Unknown"

    if len(qCard.rank_img) != 0 and len(qCard.suit_img) != 0:
        for tr in train_ranks:
            if not tr.imgs:
                continue
            class_best = 10**9
            for im in tr.imgs:
                diff  = cv2.absdiff(qCard.rank_img, im)
                score = int(np.sum(diff) / 255)
                if score < class_best:
                    class_best = score
            if class_best < best_rank_diff:
                best_rank_diff = class_best
                best_rank_name = tr.name

        for ts in train_suits:
            if not ts.imgs:
                continue
            class_best = 10**9
            for im in ts.imgs:
                diff  = cv2.absdiff(qCard.suit_img, im)
                score = int(np.sum(diff) / 255)
                if score < class_best:
                    class_best = score
            if class_best < best_suit_diff:
                best_suit_diff = class_best
                best_suit_name = ts.name

    return best_rank_name, best_suit_name, best_rank_diff, best_suit_diff


def draw_results(image, qCard):
    """Annotate the camera frame with rank/suit and a center dot."""
    if not qCard.center:
        return image
    x, y = qCard.center[0], qCard.center[1]
    cv2.circle(image, (x, y), 5, (255, 0, 0), -1)

    rank = qCard.best_rank_match
    suit = qCard.best_suit_match

    cv2.putText(image, rank + ' of', (x - 60, y - 10),
                font, 1, (0, 0, 0),     3, cv2.LINE_AA)
    cv2.putText(image, rank + ' of', (x - 60, y - 10),
                font, 1, (50, 200, 200), 2, cv2.LINE_AA)

    cv2.putText(image, suit, (x - 60, y + 25),
                font, 1, (0, 0, 0),     3, cv2.LINE_AA)
    cv2.putText(image, suit, (x - 60, y + 25),
                font, 1, (50, 200, 200), 2, cv2.LINE_AA)
    return image


# ── flattener kept for backwards-compat (V1 code path) ──────────────
def flattener(image, pts, w, h):
    """Legacy flattener — kept so any code that still calls it works.
    New code should use preprocess_card() which uses _order_corners +
    _flatten_card internally."""
    ordered = _order_corners(pts)
    warp    = _flatten_card(image, ordered, 200, 300)
    return cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
