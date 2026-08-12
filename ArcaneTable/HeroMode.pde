/**
 * HeroMode — a Hearthstone-style demo game mode.
 *
 *   • Two heroes:  PLAYER (bottom of table)  vs  OPPONENT (top).
 *   • Each starts at 1000 HP (called "health" in the UI).
 *   • 30-second turn timer.  When a turn has ≤ 10 s left a "rope"
 *     burns along the centre divider, just like Hearthstone.
 *   • Card effects (fire instantly when the card is first detected
 *     and identified on the table):
 *         ACE   →  Fireball.  Animation flies from the card centre
 *                  toward the opposing hero portrait.  150 damage.
 *         JACK  →  Healing aura on the side that played it.
 *                  +75 HP (capped at starting HP).
 *   • After an effect resolves, the on-table instruction
 *     "DISCARD THIS CARD" appears beside the card until the player
 *     physically removes it.
 *
 *   Card identity is consumed once cast — even if the camera keeps
 *   re-detecting the same id while the player is reaching to grab it,
 *   the effect won't double-fire.
 *
 *   Switch in/out of this mode with the G key in ArcaneTable.pde.
 */
class HeroMode {

  // ── Tunables ──────────────────────────────────────────────
  final int   MAX_HP            = 1000;
  final int   TURN_DURATION_MS  = 30_000;
  final int   ROPE_TRIGGER_MS   = 10_000;   // last 10 s = rope burning
  final int   ACE_DAMAGE        = 150;
  final int   JACK_HEAL         = 75;
  final int   FIREBALL_FLIGHT_MS = 900;
  final int   IMPACT_FLASH_MS   = 600;
  final int   HEAL_GLOW_MS      = 1100;
  final int   DISCARD_TOOLTIP_MS = 6000;
  final int   EFFECT_LATCH_MS   = 250;   // brief grace after first sight

  // Hero portrait anchors (used as fireball targets / glow centres)
  final float OPP_HX = WIN_W * 0.5,  OPP_HY = 70;
  final float PLR_HX = WIN_W * 0.5,  PLR_HY = WIN_H - 70;

  // ── State ─────────────────────────────────────────────────
  int playerHP    = MAX_HP;
  int opponentHP  = MAX_HP;

  static final int SIDE_PLAYER   = 0;
  static final int SIDE_OPPONENT = 1;

  // Turn-phase state (mirrors how blackjack gates camera detection by
  // state).  TURN_ACTIVE = detection ON.  BETWEEN_TURNS = detection OFF,
  // table wiped, HP preserved.  GAME_OVER = detection OFF, duel done.
  static final int TURN_ACTIVE   = 0;
  static final int BETWEEN_TURNS = 1;
  static final int GAME_OVER     = 2;

  int phase = TURN_ACTIVE;

  // How long the projection sits dark between turns before the next
  // turn auto-starts.  Same idea as the IDLE pause between blackjack
  // rounds — gives the human time to clear the table.
  final int BETWEEN_TURNS_MS = 3000;
  int phaseStartMs = 0;

  int currentTurn = SIDE_PLAYER;
  int turnStartMs = 0;

  boolean gameOver = false;
  String  winner   = "";

  // Cards whose effect has already fired this game (never fire twice)
  HashMap<String, Boolean> consumed = new HashMap<String, Boolean>();

  // Floating discard-tooltips (one per played card)
  ArrayList<DiscardTip>  discardTips  = new ArrayList<DiscardTip>();
  // Live fireball projectiles
  ArrayList<Fireball>    fireballs    = new ArrayList<Fireball>();
  // Impact flash sparks
  ArrayList<Impact>      impacts      = new ArrayList<Impact>();
  // Heal glows
  ArrayList<HealGlow>    healGlows    = new ArrayList<HealGlow>();
  // HP-change number popups
  ArrayList<DamageText>  damageTexts  = new ArrayList<DamageText>();

  // Hero portrait pulse on damage
  int playerHurtAtMs   = -9999;
  int opponentHurtAtMs = -9999;

  HeroMode() {
    reset();
  }

  void reset() {
    playerHP   = MAX_HP;
    opponentHP = MAX_HP;
    currentTurn = SIDE_PLAYER;
    phase = TURN_ACTIVE;
    phaseStartMs = millis();
    turnStartMs = millis();
    gameOver = false;
    winner = "";
    consumed.clear();
    discardTips.clear();
    fireballs.clear();
    impacts.clear();
    healGlows.clear();
    damageTexts.clear();
    println("[HERO] New duel — both heroes at " + MAX_HP + " HP");
  }

  // True only when detection should be running.  Mirrors Blackjack.isPlaying().
  boolean isPlaying() {
    return phase == TURN_ACTIVE;
  }

  // ── Per-frame update ──────────────────────────────────────
  void update() {
    if (phase == GAME_OVER) {
      tickAnimations();
      return;
    }

    if (phase == TURN_ACTIVE) {
      // Auto-end turn when timer hits zero
      if (remainingMs() <= 0) endTurn("timer");
    } else if (phase == BETWEEN_TURNS) {
      // Auto-start next turn after the cool-down expires
      if (millis() - phaseStartMs >= BETWEEN_TURNS_MS) {
        beginNextTurn();
      }
    }

    tickAnimations();
  }

  void tickAnimations() {
    // Tick projectiles
    for (int i = fireballs.size() - 1; i >= 0; i--) {
      Fireball f = fireballs.get(i);
      f.update();
      if (f.done) {
        applyDamage(f.targetSide, f.damage, f.tx, f.ty);
        impacts.add(new Impact(f.tx, f.ty));
        fireballs.remove(i);
      }
    }

    // Expire impacts / glows / discard tips / damage text
    int now = millis();
    for (int i = impacts.size()    - 1; i >= 0; i--) if (impacts.get(i).expired(now))    impacts.remove(i);
    for (int i = healGlows.size()  - 1; i >= 0; i--) if (healGlows.get(i).expired(now))  healGlows.remove(i);
    for (int i = discardTips.size()- 1; i >= 0; i--) if (discardTips.get(i).expired(now))discardTips.remove(i);
    for (int i = damageTexts.size()- 1; i >= 0; i--) if (damageTexts.get(i).expired(now))damageTexts.remove(i);
  }

  int remainingMs() {
    return TURN_DURATION_MS - (millis() - turnStartMs);
  }

  int betweenTurnsRemainingMs() {
    return BETWEEN_TURNS_MS - (millis() - phaseStartMs);
  }

  // External call from main sketch (T key or auto when timer expires).
  void endTurn(String reason) {
    if (phase != TURN_ACTIVE) return;
    println("[HERO] Turn end (" + reason + ")  — pausing detection, clearing table");
    phase = BETWEEN_TURNS;
    phaseStartMs = millis();
    // HP is preserved.  Wipe the per-turn play-state so the next turn
    // starts on a clean board — same effect as pressing R between
    // blackjack rounds, but health is left alone.
    consumed.clear();
    discardTips.clear();
    table.clear();
    facedowns.clear();
  }

  void beginNextTurn() {
    currentTurn = (currentTurn == SIDE_PLAYER) ? SIDE_OPPONENT : SIDE_PLAYER;
    phase = TURN_ACTIVE;
    phaseStartMs = millis();
    turnStartMs = millis();
    println("[HERO] Turn → " + (currentTurn == SIDE_PLAYER ? "PLAYER" : "OPPONENT"));
  }

  // Legacy alias kept for the T-key shortcut from the main sketch.
  void switchTurn() { endTurn("manual"); }

  // ── Card hook (called from main sketch onCardFlipped) ─────
  void onCardFlipped(Card c) {
    // Cards are only allowed to take effect during an active turn.
    // Between turns / after game-over: silently ignore any detection.
    if (phase != TURN_ACTIVE) return;
    if (c == null) return;
    if (consumed.containsKey(c.id)) return;

    String rank = c.rank;
    if (rank == null) return;

    // Who played it?  Use the card's table position.
    int playedBy = (c.y < WIN_H / 2) ? SIDE_OPPONENT : SIDE_PLAYER;

    if (rank.equals("ace")) {
      castFireball(c, playedBy);
      consume(c);
    } else if (rank.equals("jack")) {
      castHeal(c, playedBy);
      consume(c);
    }
    // Other ranks: ignored in this demo mode (the card just sits
    // there with no effect — the player can simply discard it).
  }

  void consume(Card c) {
    consumed.put(c.id, true);
    discardTips.add(new DiscardTip(c.x, c.y, millis()));
    // Remove from the global table so the on-table card outline goes
    // away once the player picks it up.  Re-detections of the same id
    // are blocked by `consumed`.
    table.remove(c.id);
  }

  // ── Card effects ──────────────────────────────────────────
  void castFireball(Card c, int playedBy) {
    int targetSide = (playedBy == SIDE_PLAYER) ? SIDE_OPPONENT : SIDE_PLAYER;
    float tx = (targetSide == SIDE_PLAYER) ? PLR_HX : OPP_HX;
    float ty = (targetSide == SIDE_PLAYER) ? PLR_HY : OPP_HY;
    fireballs.add(new Fireball(c.x, c.y, tx, ty, targetSide, ACE_DAMAGE));
    println("[HERO] " + (playedBy == SIDE_PLAYER ? "PLAYER" : "OPPONENT")
            + " casts Fireball  (-" + ACE_DAMAGE + " to other hero)");
  }

  void castHeal(Card c, int playedBy) {
    float hx = (playedBy == SIDE_PLAYER) ? PLR_HX : OPP_HX;
    float hy = (playedBy == SIDE_PLAYER) ? PLR_HY : OPP_HY;
    healGlows.add(new HealGlow(hx, hy));
    if (playedBy == SIDE_PLAYER) {
      int healed = min(JACK_HEAL, MAX_HP - playerHP);
      playerHP += healed;
      damageTexts.add(new DamageText(hx, hy - 50, "+" + healed, color(120, 240, 140)));
    } else {
      int healed = min(JACK_HEAL, MAX_HP - opponentHP);
      opponentHP += healed;
      damageTexts.add(new DamageText(hx, hy + 50, "+" + healed, color(120, 240, 140)));
    }
    println("[HERO] " + (playedBy == SIDE_PLAYER ? "PLAYER" : "OPPONENT")
            + " heals  (+" + JACK_HEAL + ")");
  }

  void applyDamage(int side, int dmg, float fx, float fy) {
    if (side == SIDE_PLAYER) {
      playerHP = max(0, playerHP - dmg);
      playerHurtAtMs = millis();
    } else {
      opponentHP = max(0, opponentHP - dmg);
      opponentHurtAtMs = millis();
    }
    damageTexts.add(new DamageText(fx, fy, "-" + dmg, color(255, 90, 90)));

    if (playerHP <= 0 || opponentHP <= 0) {
      gameOver = true;
      winner = (playerHP <= 0) ? "OPPONENT WINS" : "PLAYER WINS";
      phase = GAME_OVER;
      phaseStartMs = millis();
      println("[HERO] " + winner);
    }
  }

  // ── Drawing ──────────────────────────────────────────────
  void draw() {
    drawBackground();
    drawHero(false);              // opponent
    drawHero(true);               // player
    drawHealGlows();
    drawCenterRope();             // divider with rope timer
    drawTableCards();
    drawFireballs();
    drawImpacts();
    drawDiscardTips();
    drawDamageTexts();
    drawHUD();
    if (gameOver) drawGameOver();
  }

  void drawBackground() {
    background(20, 8, 36);
    noStroke();
    for (int y = 0; y < WIN_H; y += 4) {
      fill(28 + sin(y * 0.015 + millis() * 0.0003) * 6,
           10,
           48 + cos(y * 0.02) * 6);
      rect(0, y, WIN_W, 4);
    }
  }

  void drawHero(boolean isPlayer) {
    float hx = isPlayer ? PLR_HX : OPP_HX;
    float hy = isPlayer ? PLR_HY : OPP_HY;
    int   hp = isPlayer ? playerHP : opponentHP;
    int   hurt = isPlayer ? playerHurtAtMs : opponentHurtAtMs;
    String name = isPlayer ? "PLAYER" : "OPPONENT";

    // Hurt shake / red flash
    float dx = 0, dy = 0;
    float hurtT = (millis() - hurt) / 350.0;
    if (hurtT < 1) {
      dx = (random(1) - 0.5) * 14 * (1 - hurtT);
      dy = (random(1) - 0.5) * 14 * (1 - hurtT);
    }

    pushMatrix();
    translate(hx + dx, hy + dy);

    // Portrait disc
    noStroke();
    for (int k = 6; k >= 1; k--) {
      fill(255, 200, 80, 18);
      ellipse(0, 0, 130 + k * 6, 130 + k * 6);
    }
    fill(50, 30, 18);
    ellipse(0, 0, 110, 110);
    stroke(255, 215, 70);
    strokeWeight(4);
    noFill();
    ellipse(0, 0, 110, 110);

    // Hero glyph (sword/shield-ish)
    noStroke();
    fill(255, 220, 120);
    textAlign(CENTER, CENTER);
    textSize(46);
    text(isPlayer ? "♛" : "♚", 0, -4);

    // HP gem under (player) / over (opponent) portrait
    float gemY = isPlayer ? -78 : 78;
    fill(0, 220);
    stroke(255, 215, 70);
    strokeWeight(2);
    ellipse(0, gemY, 64, 64);
    noStroke();
    fill(255, 90, 90);
    textAlign(CENTER, CENTER);
    textSize(22);
    text(hp, 0, gemY + 1);

    // HP bar to the side
    float barW = 280, barH = 18;
    float by = -barH / 2;
    float bx = isPlayer ? 80 : 80;
    drawHpBar(bx, by, barW, barH, hp);

    // Name label
    fill(255, 230, 180);
    textSize(16);
    textAlign(LEFT, CENTER);
    text(name, bx, by + barH + 14);

    popMatrix();
  }

  void drawHpBar(float x, float y, float w, float h, int hp) {
    float frac = hp / (float)MAX_HP;
    noStroke();
    fill(0, 200);
    rect(x, y, w, h, 4);
    // Fill
    color cBar;
    if (frac > 0.5)      cBar = color(120, 220, 120);
    else if (frac > 0.25) cBar = color(240, 200, 90);
    else                 cBar = color(230, 80, 80);
    fill(cBar);
    rect(x + 2, y + 2, (w - 4) * frac, h - 4, 3);
    stroke(255, 215, 70, 200);
    strokeWeight(1.5);
    noFill();
    rect(x, y, w, h, 4);
    // text
    noStroke();
    fill(255);
    textAlign(LEFT, CENTER);
    textSize(12);
    text(hp + " / " + MAX_HP, x + 6, y + h / 2 - 1);
  }

  // Centre divider with Hearthstone-style burning rope when time low
  void drawCenterRope() {
    float y  = WIN_H / 2;
    float x0 = 60, x1 = WIN_W - 60;

    // Between-turns banner — calm divider + "TURN OVER" pill
    if (phase == BETWEEN_TURNS) {
      stroke(180, 180, 220, 200);
      strokeWeight(3);
      line(x0, y, x1, y);
      noStroke();
      fill(255, 215, 70);
      ellipse(x0, y, 14, 14);
      ellipse(x1, y, 14, 14);

      int s = max(0, betweenTurnsRemainingMs()) / 1000 + 1;
      String nextSide = (currentTurn == SIDE_PLAYER ? "OPPONENT" : "PLAYER");
      String msg = "TURN OVER — clear the table   "
                 + nextSide + "'s turn in " + s + "s";
      textAlign(CENTER, CENTER);
      textSize(20);
      float tw = textWidth(msg) + 40;
      rectMode(CENTER);
      fill(0, 230);
      noStroke();
      rect(WIN_W / 2, y, tw, 40, 18);
      stroke(180, 180, 220, 220);
      strokeWeight(1.5);
      noFill();
      rect(WIN_W / 2, y, tw, 40, 18);
      fill(255);
      noStroke();
      text(msg, WIN_W / 2, y);
      return;
    }

    int rem = remainingMs();
    boolean rope = rem <= ROPE_TRIGGER_MS;

    if (!rope) {
      // Calm divider
      stroke(255, 215, 70, 220);
      strokeWeight(3);
      line(x0, y, x1, y);
    } else {
      // Burning rope: pre-burn length shrinks from both ends toward centre
      float ropeT = constrain(1 - rem / (float)ROPE_TRIGGER_MS, 0, 1);
      float midX  = (x0 + x1) * 0.5;
      float halfLen = (x1 - x0) * 0.5;
      float curHalf = halfLen * (1 - ropeT * 0.92);

      // Charred / black remaining rope
      pushStyle();
      stroke(120, 70, 35);
      strokeWeight(7);
      line(midX - curHalf, y, midX + curHalf, y);

      // Bright rope core
      stroke(220, 170, 90);
      strokeWeight(4);
      line(midX - curHalf, y, midX + curHalf, y);

      // Flames at each end
      for (int side = -1; side <= 1; side += 2) {
        float fx = midX + curHalf * side;
        drawFlame(fx, y);
      }
      popStyle();
    }

    // End caps
    noStroke();
    fill(255, 215, 70);
    ellipse(x0, y, 14, 14);
    ellipse(x1, y, 14, 14);

    // Turn / timer label
    int rs = max(0, rem) / 1000;
    String turnTxt = (currentTurn == SIDE_PLAYER ? "PLAYER TURN" : "OPPONENT TURN")
                     + "   " + nf(rs, 2) + "s";
    textAlign(CENTER, CENTER);
    textSize(20);
    float tw = textWidth(turnTxt) + 40;
    rectMode(CENTER);
    fill(0, 220);
    noStroke();
    rect(WIN_W / 2, y, tw, 38, 18);
    stroke(rope ? color(255, 130, 60) : color(255, 215, 70), 220);
    strokeWeight(1.5);
    noFill();
    rect(WIN_W / 2, y, tw, 38, 18);
    fill(rope ? color(255, 180, 120) : 255);
    noStroke();
    text(turnTxt, WIN_W / 2, y);
  }

  void drawFlame(float x, float y) {
    pushStyle();
    noStroke();
    for (int i = 0; i < 6; i++) {
      float r  = random(8, 22);
      float ox = random(-6, 6);
      float oy = random(-14, -2);
      fill(255, 100 + random(120), 30, 130);
      ellipse(x + ox, y + oy, r, r * 1.3);
    }
    for (int i = 0; i < 4; i++) {
      fill(255, 220, 120, 200);
      ellipse(x + random(-3, 3), y + random(-8, 0), random(4, 9), random(6, 12));
    }
    popStyle();
  }

  // Cards currently on the table — drawn as black rects with a gold
  // border (same idea as the blackjack Zone draw), so the projector
  // doesn't bleed graphics onto the physical cards.
  void drawTableCards() {
    final float CW = 215, CH = 300;
    for (Card c : table.values()) {
      if (consumed.containsKey(c.id)) continue;
      pushStyle();
      rectMode(CENTER);
      fill(0);
      noStroke();
      rect(c.x, c.y, CW, CH, 10);
      noFill();
      stroke(255, 215, 70, 220);
      strokeWeight(3);
      rect(c.x, c.y, CW, CH, 10);
      popStyle();
    }
  }

  void drawFireballs() {
    for (Fireball f : fireballs) f.draw();
  }

  void drawImpacts() {
    for (Impact i : impacts) i.draw();
  }

  void drawHealGlows() {
    for (HealGlow g : healGlows) g.draw();
  }

  void drawDiscardTips() {
    for (DiscardTip t : discardTips) t.draw();
  }

  void drawDamageTexts() {
    for (DamageText t : damageTexts) t.draw();
  }

  void drawHUD() {
    fill(220, 220, 240, 200);
    textAlign(LEFT, BOTTOM);
    textSize(12);
    text("HERO MODE   [G] back to blackjack   [N] new duel   [T] end turn" +
         "    play  ACE = fireball (-" + ACE_DAMAGE + "), JACK = heal (+" + JACK_HEAL + ")",
         10, WIN_H - 8);

    textAlign(RIGHT, BOTTOM);
    text("Cards on table: " + table.size(),
         WIN_W - 10, WIN_H - 8);
  }

  void drawGameOver() {
    pushStyle();
    rectMode(CENTER);
    noStroke();
    fill(0, 200);
    rect(WIN_W / 2, WIN_H / 2, WIN_W, WIN_H);
    textAlign(CENTER, CENTER);
    textSize(72);
    fill(255, 220, 80);
    text(winner, WIN_W / 2, WIN_H / 2 - 30);
    textSize(20);
    fill(220);
    text("press  N  for new duel,  G  to switch back to blackjack",
         WIN_W / 2, WIN_H / 2 + 40);
    popStyle();
  }
}


// ─────────────────────────────────────────────────────────────
//  ANIMATION HELPERS
// ─────────────────────────────────────────────────────────────

class Fireball {
  float sx, sy, tx, ty;
  int   targetSide;
  int   damage;
  int   bornMs;
  boolean done = false;

  Fireball(float sx, float sy, float tx, float ty, int targetSide, int dmg) {
    this.sx = sx; this.sy = sy;
    this.tx = tx; this.ty = ty;
    this.targetSide = targetSide;
    this.damage = dmg;
    this.bornMs = millis();
  }

  float t() {
    return constrain((millis() - bornMs) / (float)hero.FIREBALL_FLIGHT_MS, 0, 1);
  }

  void update() {
    if (t() >= 1) done = true;
  }

  void draw() {
    float tt = t();
    // Slight arc — fireball curves upward at midpoint
    float mx = lerp(sx, tx, tt);
    float my = lerp(sy, ty, tt) - sin(tt * PI) * 80;

    pushStyle();
    noStroke();

    // Trail (8 lagging samples)
    for (int k = 8; k >= 1; k--) {
      float kt = constrain(tt - k * 0.04, 0, 1);
      float lx = lerp(sx, tx, kt);
      float ly = lerp(sy, ty, kt) - sin(kt * PI) * 80;
      float r  = 28 - k * 2;
      fill(255, 120 + k * 6, 30, 30 + (8 - k) * 14);
      ellipse(lx, ly, r, r);
    }

    // Core
    fill(255, 240, 150, 240);
    ellipse(mx, my, 22, 22);
    fill(255, 130, 30, 210);
    ellipse(mx, my, 36, 36);
    fill(255, 80, 30, 110);
    ellipse(mx, my, 60, 60);

    // Sparks
    for (int i = 0; i < 5; i++) {
      float a = random(TWO_PI);
      float d = random(8, 30);
      fill(255, 200, 100, 180);
      ellipse(mx + cos(a) * d, my + sin(a) * d, 3, 3);
    }
    popStyle();
  }
}

class Impact {
  float x, y;
  int bornMs;
  Impact(float x, float y) { this.x = x; this.y = y; bornMs = millis(); }
  boolean expired(int now) { return now - bornMs > hero.IMPACT_FLASH_MS; }
  void draw() {
    float t = (millis() - bornMs) / (float)hero.IMPACT_FLASH_MS;
    if (t > 1) return;
    pushStyle();
    noStroke();
    for (int i = 0; i < 6; i++) {
      float r = lerp(40, 200, t);
      fill(255, 180 - i * 20, 60, (int)(220 * (1 - t)));
      ellipse(x, y, r + i * 12, r + i * 12);
    }
    int N = 22;
    for (int i = 0; i < N; i++) {
      float a = TWO_PI * i / N;
      float d = lerp(20, 140, t);
      fill(255, 220, 120, (int)(255 * (1 - t)));
      ellipse(x + cos(a) * d, y + sin(a) * d, 6 * (1 - t) + 2, 6 * (1 - t) + 2);
    }
    popStyle();
  }
}

class HealGlow {
  float x, y;
  int bornMs;
  HealGlow(float x, float y) { this.x = x; this.y = y; bornMs = millis(); }
  boolean expired(int now) { return now - bornMs > hero.HEAL_GLOW_MS; }
  void draw() {
    float t = (millis() - bornMs) / (float)hero.HEAL_GLOW_MS;
    if (t > 1) return;
    pushStyle();
    noStroke();
    for (int k = 8; k >= 1; k--) {
      float r = lerp(80, 260, t) + k * 4;
      fill(120, 240, 140, (int)(40 * (1 - t)));
      ellipse(x, y, r, r);
    }
    // Rising plus signs
    for (int i = 0; i < 6; i++) {
      float ph = (t + i * 0.13) % 1.0;
      float px = x + sin(i * 1.2 + bornMs * 0.001) * 60;
      float py = y - ph * 110;
      fill(180, 255, 180, (int)(255 * (1 - ph)));
      rect(px - 2, py - 8, 4, 16);
      rect(px - 8, py - 2, 16, 4);
    }
    popStyle();
  }
}

class DiscardTip {
  float x, y;
  int bornMs;
  DiscardTip(float x, float y, int t) { this.x = x; this.y = y; bornMs = t; }
  boolean expired(int now) { return now - bornMs > hero.DISCARD_TOOLTIP_MS; }
  void draw() {
    int age = millis() - bornMs;
    float fade = 1.0;
    if (age > hero.DISCARD_TOOLTIP_MS - 600) {
      fade = constrain((hero.DISCARD_TOOLTIP_MS - age) / 600.0, 0, 1);
    }
    float pulse = 0.7 + 0.3 * sin(age * 0.012);

    pushStyle();
    rectMode(CENTER);
    textAlign(CENTER, CENTER);
    String msg = "DISCARD THIS CARD";
    textSize(18);
    float tw = textWidth(msg) + 24;
    float ty = y - 180;  // above the card
    if (ty < 20) ty = y + 180;  // flip below if top-clipped

    noStroke();
    fill(0, (int)(220 * fade));
    rect(x, ty, tw, 36, 10);
    stroke(255, 80, 80, (int)(255 * fade * pulse));
    strokeWeight(2);
    noFill();
    rect(x, ty, tw, 36, 10);
    noStroke();
    fill(255, 220, 220, (int)(255 * fade));
    text(msg, x, ty);

    // little arrow back toward the card
    stroke(255, 80, 80, (int)(220 * fade));
    strokeWeight(2);
    line(x, ty + 18, x, y - 110);
    popStyle();
  }
}

class DamageText {
  float x, y;
  String s;
  color c;
  int bornMs;
  final int LIFE = 1200;
  DamageText(float x, float y, String s, color c) {
    this.x = x; this.y = y; this.s = s; this.c = c;
    this.bornMs = millis();
  }
  boolean expired(int now) { return now - bornMs > LIFE; }
  void draw() {
    float t = (millis() - bornMs) / (float)LIFE;
    if (t > 1) return;
    pushStyle();
    textAlign(CENTER, CENTER);
    textSize(lerp(38, 26, t));
    fill(red(c), green(c), blue(c), (int)(255 * (1 - t)));
    text(s, x, y - t * 70);
    popStyle();
  }
}
