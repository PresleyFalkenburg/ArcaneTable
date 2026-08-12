// =============================================
//  ARCANE TABLE  —  BLACKJACK
// =============================================
//  Receives OSC from CardDetector2.py:
//    /card/detected    [card_id, gx, gy]
//    /card/lost        [card_id]
//    /cards/facedown   [x1, y1, x2, y2, ...]
//
//  Coordinate space:
//    The Python detector defines the game space with 4 mouse clicks in
//    the camera view at startup, then warps every frame to a fixed
//    1280×720 rectangle.  Coords arriving over OSC are ALREADY in that
//    rectangle, which is the same size as this Processing window — so
//    we use them directly with no further calibration.
//
//  Physical layout (game-space 1280×720):
//     ┌────────────────────────────┐
//     │        DEALER ZONE         │  ← top half (y < 360)
//     ├────────────────────────────┤
//     │        PLAYER ZONE         │  ← bottom half (y ≥ 360)
//     └────────────────────────────┘
//
//  Game controls:
//    D — Deal new round
//    S — Stand (player → dealer turn, or resolve)
//    R — Reset current round
//
//  Demo (no camera):
//    Left-click   — add a random face-up card at cursor
//    Right-click  — add a face-down card at cursor
// =============================================

import oscP5.*;
import netP5.*;

// ─── Window / Game-space dimensions ─────────
final int WIN_W    = 1280;
final int WIN_H    = 720;
final int OSC_PORT = 12000;        // we LISTEN here for /card/* from Python

// ─── Stealth mode (camera-friendly capture window) ──────────────
//   When enabled (M key), the projector periodically dims to a
//   shallow trough so OpenCV can capture a less-contaminated frame.
//   We project black on the cards anyway (Zone.drawCard), so the
//   stealth dip only needs to handle areas of the projection that
//   are NOT card-covered — where surrounding decoration light could
//   bleed onto a newly-placed card.  That means we can keep the
//   dip subtle — long bright phase, brief shallow dip, slow fades.
//
//   Tuning notes:
//     • Cycle = BRIGHT + DARK ms.  Lower cycle → more frequent dim
//       (more sample frames for the camera, more visible flicker).
//     • DARK_ALPHA = trough brightness (0 = full black, 1 = no dim).
//       Aim for the highest value that still gives reliable detection
//       — many setups work fine at 0.5 (50%).
//     • FADE_MS = ease-in/out, the bigger the better for invisibility,
//       up to (DARK_MS / 2 - 1) before the held-dim phase disappears.
final int   PYTHON_OSC_PORT    = 12001;
final int   STEALTH_BRIGHT_MS  = 1170;  // long bright phase (cycle ≈ 1.3 s)
final int   STEALTH_DARK_MS    = 130;   // brief dip — most of it is fading
final int   STEALTH_FADE_MS    = 45;    // smooth fades on each side
final float STEALTH_DARK_ALPHA = 0.35;  // dip to 35 % brightness, never black

// If no /cards/facedown message for this long, drop all facedowns.
final int FACEDOWN_TIMEOUT_MS = 800;

// A reported face-down position closer than this (in window pixels) to
// any already-identified card is treated as a brief mis-read of that
// known card and suppressed — prevents a phantom face-down from being
// drawn on top of a known card while detection flickers.
final float FACEDOWN_NEAR_KNOWN_PX = 70;

// NOTE: Identity-debounce now lives entirely on the Python side
// (CardDetector2.py — Slot tracker).  Processing receives a clean,
// already-debounced stream: one id per real card, position updated each
// frame.  We track cards by id here.

// ─── Globals ───────────────────────────────
OscP5      osc;
NetAddress pythonAddr;
Zone       dealerZone, playerZone;
Blackjack  game;
HeroMode   hero;

// ─── Game mode (toggle with G) ─────────────
// MODE_BLACKJACK keeps the original blackjack logic exactly as before.
// MODE_HERO swaps to the Hearthstone-style demo (HP, turn timer, rope,
// fireballs for aces, heals for jacks).
static final int MODE_BLACKJACK = 0;
static final int MODE_HERO      = 1;
int gameMode = MODE_BLACKJACK;

boolean stealthMode   = false;   // toggled by M
boolean stealthIsDark = false;   // current phase tracking (for OSC edge sends)

// Tracks the last play/pause state we sent to Python.  When this flips
// (because game state moved into or out of an active-play phase) we
// send /detect/resume or /detect/pause so Python knows whether to run
// the card-detection pipeline.  Default false matches Python's default
// "paused" boot state, so on startup nothing is detected until you
// actually press D.
boolean lastDetectionState = false;

// Every identified card currently on the table: id → Card
HashMap<String, Card> table = new HashMap<String, Card>();

// Face-down cards (no stable id): list of (x, y) pairs in game-space
ArrayList<float[]> facedowns = new ArrayList<float[]>();
int lastFacedownMs = 0;

// ═══════════════════════════════════════════
void setup() {
  size(1280, 720);
  frameRate(60);

  dealerZone = new Zone("DEALER", 0, 0,         WIN_W, WIN_H / 2);
  playerZone = new Zone("PLAYER", 0, WIN_H / 2, WIN_W, WIN_H / 2);

  game = new Blackjack(dealerZone, playerZone);
  hero = new HeroMode();

  osc         = new OscP5(this, OSC_PORT);
  pythonAddr  = new NetAddress("127.0.0.1", PYTHON_OSC_PORT);
  println("[OSC] Listening on port " + OSC_PORT);
  println("[OSC] Sending /cap/* to Python on port " + PYTHON_OSC_PORT);
  println("[INFO] Define the game space with 4 mouse clicks in CardDetector2.py.");
  println("[INFO] Press M for stealth-capture mode (camera-friendly).");
}

// ═══════════════════════════════════════════
void draw() {

  // Expire stale facedowns (camera stopped sending)
  if (millis() - lastFacedownMs > FACEDOWN_TIMEOUT_MS) {
    facedowns.clear();
  }

  // ── Mode routing ──────────────────────────
  if (gameMode == MODE_HERO) {
    drawHeroFrame();
  } else {
    drawBlackjackFrame();
  }

  // ── Stealth overlay LAST so it dims everything above ──
  if (stealthMode) applyStealthOverlay();
}

// ─── Blackjack mode frame (unchanged behavior) ───────────────
void drawBlackjackFrame() {
  // Sort each card into a zone every frame
  dealerZone.clear();
  playerZone.clear();
  for (Card c : table.values()) {
    if (c.y < WIN_H / 2) dealerZone.addCard(c);
    else                 playerZone.addCard(c);
  }
  for (float[] fd : facedowns) {
    if (fd[1] < WIN_H / 2) dealerZone.addFacedown(fd[0], fd[1]);
    else                   playerZone.addFacedown(fd[0], fd[1]);
  }

  // Advance the game state machine
  game.update();

  // ── Sync detection on/off to Python ──
  boolean wantDetect = game.isPlaying();
  syncDetect(wantDetect, "state=" + game.stateName(game.state));

  // ── Draw ──────────────────────────────────
  background(0, 80, 30);
  noStroke();
  for (int y = 0; y < WIN_H; y += 4) {
    fill(0, 70 + sin(y * 0.02) * 4, 25);
    rect(0, y, WIN_W, 4);
  }

  dealerZone.draw(game.hideDealerHole());
  playerZone.draw(false);

  drawOuterBoundary();
  drawCenterBanner();
  drawOutcomeAnimation();
  drawControlsHint();
}

// ─── Hero mode frame ─────────────────────────────────────────
void drawHeroFrame() {
  hero.update();
  // Detection is ON only during an active turn — mirrors how blackjack
  // pauses between rounds.  Between-turns and game-over both → OFF.
  boolean wantDetect = hero.isPlaying();
  syncDetect(wantDetect, "hero phase=" + hero.phase);
  hero.draw();
  drawOuterBoundary();
}

void syncDetect(boolean wantDetect, String reason) {
  if (wantDetect != lastDetectionState) {
    OscMessage m = new OscMessage(wantDetect ? "/detect/resume"
                                              : "/detect/pause");
    osc.send(m, pythonAddr);
    lastDetectionState = wantDetect;
    println("[DETECT] " + (wantDetect ? "RESUMED  (" + reason + ")"
                                       : "PAUSED   (" + reason + ")"));
  }
}

// ═══════════════════════════════════════════
//  OUTCOME ANIMATION  (fires on game.state == RESOLVED)
// ═══════════════════════════════════════════
//  • A pulsing halo behind the banner.
//  • A 60-particle confetti burst out from the center for the first
//    2.5 s, with light gravity and a gentle ease-out.
//  • Hue picked by outcome:  player win = gold, dealer win = red,
//    push = cyan.
void drawOutcomeAnimation() {
  if (!game.isResolved())  return;
  if (game.outcome == null || game.outcome.length() == 0) return;

  int elapsed = millis() - game.outcomeShownAtMs;

  color hue;
  String o = game.outcome;
  if (o.indexOf("PLAYER WINS") >= 0 || o.indexOf("BLACKJACK") >= 0
      || o.indexOf("DEALER BUST") >= 0) {
    hue = color(255, 220,  80);    // gold
  } else if (o.indexOf("DEALER WINS") >= 0 || o.indexOf("PLAYER BUST") >= 0) {
    hue = color(220,  60,  60);    // red
  } else {
    hue = color( 80, 200, 240);    // cyan (push)
  }

  drawOutcomePulse(elapsed, hue);
  if (elapsed < 2500) drawOutcomeBurst(elapsed, hue);
}

void drawOutcomePulse(int elapsed, color hue) {
  // Soft pulsing ellipse behind the banner — slow continuous breathing
  // even after the burst is done.
  float bx = WIN_W * 0.5;
  float by = WIN_H * 0.5 + 56;
  float phase = (millis() % 1400) / 1400.0;
  float pulse = 0.55 + 0.45 * sin(phase * TWO_PI);

  pushStyle();
  noStroke();
  for (int k = 8; k >= 1; k--) {
    int a = (int)(38 * pulse * (k / 8.0));
    fill(red(hue), green(hue), blue(hue), a);
    ellipse(bx, by, 360 + k * 14, 140 + k * 6);
  }
  popStyle();
}

void drawOutcomeBurst(int elapsed, color hue) {
  // 60 particles radiating from the center divider, with light gravity.
  float cx = WIN_W * 0.5;
  float cy = WIN_H * 0.5;

  int   N = 60;
  float dur = 2500.0;
  float t   = constrain(elapsed / dur, 0, 1);

  pushStyle();
  noStroke();
  for (int i = 0; i < N; i++) {
    float angle  = TWO_PI * i / N + sin(i * 1.7) * 0.35
                                  + cos(i * 0.5) * 0.18;
    float speed  = 260 + ((i * 13) % 11) * 32;
    // Ease-out: dist = speed*t*(2-t)
    float dist   = speed * t * (2.0 - t);
    float px     = cx + cos(angle) * dist;
    float py     = cy + sin(angle) * dist + 220 * t * t;   // gravity

    int   a    = (int)(255 * pow(1 - t, 1.4));
    fill(red(hue), green(hue), blue(hue), a);

    float size = lerp(11, 2.5, t);
    ellipse(px, py, size, size);
  }
  popStyle();
}

// ═══════════════════════════════════════════
//  STEALTH MODE
// ═══════════════════════════════════════════
//  Periodically blacks out the projection for STEALTH_DARK_MS so the
//  camera can grab a frame with no projector light interfering.  We
//  smooth-fade in and out (lerp over STEALTH_FADE_MS) so the human
//  eye perceives little to no flicker, while the camera, exposing for
//  longer than the fades, gets a clean dark frame in the middle of
//  the dark phase.
void applyStealthOverlay() {
  int   cycleMs  = STEALTH_BRIGHT_MS + STEALTH_DARK_MS;
  int   t        = millis() % cycleMs;
  boolean isDark = t >= STEALTH_BRIGHT_MS;

  // Edge-triggered OSC to Python
  if (isDark != stealthIsDark) {
    OscMessage m = new OscMessage(isDark ? "/cap/dark" : "/cap/light");
    osc.send(m, pythonAddr);
    stealthIsDark = isDark;
  }

  if (!isDark) return;     // bright phase — no overlay

  // Dim factor 0..1 (0 = full bright, 1 = STEALTH_DARK_ALPHA)
  int  intoDark = t - STEALTH_BRIGHT_MS;
  int  before   = STEALTH_DARK_MS - intoDark;
  float dim;
  if (intoDark < STEALTH_FADE_MS) {
    dim = lerp(0.0, 1.0, intoDark / (float)STEALTH_FADE_MS);
  } else if (before < STEALTH_FADE_MS) {
    dim = lerp(0.0, 1.0, before / (float)STEALTH_FADE_MS);
  } else {
    dim = 1.0;
  }

  // Black overlay alpha: dim=1 → fully (1-DARK_ALPHA) opaque
  noStroke();
  fill(0, dim * (1.0 - STEALTH_DARK_ALPHA) * 255);
  rectMode(CORNER);
  rect(0, 0, WIN_W, WIN_H);
}

// ═══════════════════════════════════════════
//  OUTER GAME BOUNDARY (projected play area)
// ═══════════════════════════════════════════
//  Big L-shaped corner marks at the very edge of the window.  Together
//  with the per-zone boundaries these tell players exactly where the
//  projected "table" is.
void drawOuterBoundary() {
  pushStyle();
  noFill();

  // Slow breath in sync with zone glow
  float phase = (millis() % 4500) / 4500.0;
  float pulse = 0.78 + 0.22 * sin(phase * TWO_PI);

  // Layered glow on the corner brackets (multi-pass alpha)
  for (int k = 18; k >= 6; k -= 4) {
    stroke(255, 215, 70, (int)(35 * pulse));
    strokeWeight(k);
    drawCornerBrackets(80);
  }

  // Crisp main brackets
  stroke(255, 215, 70, (int)(255 * pulse));
  strokeWeight(6);
  drawCornerBrackets(80);

  // Tiny inner anchor dots
  noStroke();
  fill(255, 215, 70, (int)(255 * pulse));
  ellipse(20,         20,         8, 8);
  ellipse(WIN_W - 20, 20,         8, 8);
  ellipse(WIN_W - 20, WIN_H - 20, 8, 8);
  ellipse(20,         WIN_H - 20, 8, 8);

  popStyle();
}

void drawCornerBrackets(float L) {
  // TL
  line(0, 0, L, 0);   line(0, 0, 0, L);
  // TR
  line(WIN_W, 0, WIN_W - L, 0);   line(WIN_W, 0, WIN_W, L);
  // BR
  line(WIN_W, WIN_H, WIN_W - L, WIN_H);   line(WIN_W, WIN_H, WIN_W, WIN_H - L);
  // BL
  line(0, WIN_H, L, WIN_H);   line(0, WIN_H, 0, WIN_H - L);
}

// ═══════════════════════════════════════════
void drawCenterBanner() {
  // Prominent dealer / player divider
  stroke(255, 215, 70, 230);
  strokeWeight(3);
  line(60, WIN_H / 2, WIN_W - 60, WIN_H / 2);

  // Ornament caps at each end of the divider
  noStroke();
  fill(255, 215, 70);
  ellipse(60,          WIN_H / 2, 14, 14);
  ellipse(WIN_W - 60,  WIN_H / 2, 14, 14);

  // Status text in a pill on top of the divider
  textSize(22);
  String msg = game.statusMessage();
  float tw   = textWidth(msg) + 40;

  rectMode(CENTER);
  fill(0, 220);
  noStroke();
  rect(WIN_W / 2, WIN_H / 2, tw, 42, 20);
  stroke(255, 215, 70, 200);
  strokeWeight(1.5);
  noFill();
  rect(WIN_W / 2, WIN_H / 2, tw, 42, 20);

  fill(255);
  noStroke();
  textAlign(CENTER, CENTER);
  text(msg, WIN_W / 2, WIN_H / 2);

  // Outcome banner below the divider
  if (game.outcome.length() > 0) {
    textSize(36);
    String om = game.outcome;
    float ow  = textWidth(om) + 48;
    fill(0, 210);
    rect(WIN_W / 2, WIN_H / 2 + 56, ow, 56, 12);
    fill(255, 220, 80);
    text(om, WIN_W / 2, WIN_H / 2 + 56);
  }
}

void drawControlsHint() {
  fill(220, 220, 240, 200);
  textAlign(LEFT, BOTTOM);
  textSize(12);
  text("OSC:" + OSC_PORT +
       "    [D] deal   [S] stand   [R] reset   [M] stealth" +
       (stealthMode ? "*" : "") +
       "    [G] switch to Hero Mode" +
       "    click = demo face-up,  right-click = demo face-down",
       10, WIN_H - 8);

  textAlign(RIGHT, BOTTOM);
  text("Cards: " + table.size() + "   Face-down: " + facedowns.size(),
       WIN_W - 10, WIN_H - 8);
}

// ═══════════════════════════════════════════
//  OSC RECEIVER
// ═══════════════════════════════════════════
//  Coordinates arriving here are already in game-space pixels (Python
//  has warped them out of camera distortion), so they map 1:1 onto our
//  Processing window.  No homography in this sketch any more.
void oscEvent(OscMessage msg) {

  if (msg.checkAddrPattern("/card/detected")) {
    String id = msg.get(0).stringValue();
    float  gx = msg.get(1).floatValue();
    float  gy = msg.get(2).floatValue();

    // In hero mode, cards that have already been cast & discarded must
    // not re-spawn if the camera glimpses them again.
    if (gameMode == MODE_HERO && hero.consumed.containsKey(id)) {
      return;
    }

    Card existing = table.get(id);
    if (existing == null) {
      // Python's Slot tracker has confirmed this id with debounce, so a
      // brand-new id here is a real new card — commit instantly.
      Card c = new Card(id, gx, gy);
      table.put(id, c);
      println("[NEW]  " + id + "  → " + (gy < WIN_H/2 ? "DEALER/OPP" : "PLAYER") +
              "  (value " + c.baseValue() + ")");
      if (gameMode == MODE_HERO) hero.onCardFlipped(c);
      else                       game.onCardFlipped(c);
    } else {
      existing.x = gx;
      existing.y = gy;
    }
  }

  else if (msg.checkAddrPattern("/card/lost")) {
    // INTENTIONAL NO-OP.  Once a card has been identified we lock it in
    // for the rest of the round — only its position keeps updating, via
    // future /card/detected events.  The card is removed only when the
    // round resets ([D] deal or [R] reset).
  }

  else if (msg.checkAddrPattern("/cards/facedown")) {
    facedowns.clear();
    int n = msg.arguments().length;
    for (int i = 0; i + 1 < n; i += 2) {
      float fx = msg.get(i    ).floatValue();
      float fy = msg.get(i + 1).floatValue();

      // Skip face-down points that are right on top of a card we already
      // know — those are almost always brief mis-reads of that card.
      if (isNearKnownCard(fx, fy)) continue;
      facedowns.add(new float[]{ fx, fy });
    }
    lastFacedownMs = millis();
  }
}

// Is (fx,fy) within FACEDOWN_NEAR_KNOWN_PX of any identified card?
boolean isNearKnownCard(float fx, float fy) {
  for (Card c : table.values()) {
    float dx = c.x - fx;
    float dy = c.y - fy;
    if (dx * dx + dy * dy < FACEDOWN_NEAR_KNOWN_PX * FACEDOWN_NEAR_KNOWN_PX)
      return true;
  }
  return false;
}

// ═══════════════════════════════════════════
//  KEYBOARD
// ═══════════════════════════════════════════
void keyPressed() {
  // ── Mode toggle (works in both modes) ──
  if (key == 'g' || key == 'G') {
    gameMode = (gameMode == MODE_BLACKJACK) ? MODE_HERO : MODE_BLACKJACK;
    table.clear();
    facedowns.clear();
    if (gameMode == MODE_HERO) {
      hero.reset();
      println("[MODE] HERO  (Hearthstone-style duel)");
    } else {
      game.reset();
      println("[MODE] BLACKJACK");
    }
    return;
  }

  // ── Hero-mode-only keys ──
  if (gameMode == MODE_HERO) {
    if (key == 'n' || key == 'N') {
      table.clear();
      facedowns.clear();
      hero.reset();
    }
    if (key == 't' || key == 'T') {
      hero.switchTurn();
    }
    if (key == 'm' || key == 'M') {
      toggleStealth();
    }
    return;
  }

  // ── Blackjack-mode keys (unchanged) ──
  if (key == 'd' || key == 'D') {
    // New round — wipe any cards locked in from the previous round.
    table.clear();
    facedowns.clear();
    game.deal();
  }
  if (key == 's' || key == 'S') game.stand();
  if (key == 'r' || key == 'R') {
    game.reset();
    table.clear();
    facedowns.clear();
  }
  if (key == 'm' || key == 'M') {
    toggleStealth();
  }
}

void toggleStealth() {
  stealthMode = !stealthMode;
  if (!stealthMode) {
    OscMessage msg = new OscMessage("/cap/light");
    osc.send(msg, pythonAddr);
    stealthIsDark = false;
  }
  println("[STEALTH] " + (stealthMode ? "ON" : "OFF"));
}

// ═══════════════════════════════════════════
//  MOUSE (demo input — no camera needed)
// ═══════════════════════════════════════════
void mousePressed() {

  if (mouseButton == LEFT) {
    String[] ranks = {"two","three","four","five","six","seven","eight",
                      "nine","ten","jack","queen","king","ace"};
    String[] suits = {"hearts","diamonds","clubs","spades"};
    String id = ranks[int(random(ranks.length))] + "_of_" +
                suits[int(random(suits.length))];
    id += "_" + int(random(10000));      // unique suffix for demo
    Card c = new Card(id, mouseX, mouseY);
    table.put(id, c);
    println("[DEMO] " + id);
    if (gameMode == MODE_HERO) hero.onCardFlipped(c);
    else                       game.onCardFlipped(c);
  } else if (mouseButton == RIGHT) {
    facedowns.add(new float[]{mouseX, mouseY});
    lastFacedownMs = millis();
    println("[DEMO] facedown @ " + mouseX + "," + mouseY);
  }
}
