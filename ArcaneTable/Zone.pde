/**
 * Zone — a rectangular region of the table (DEALER or PLAYER).
 *
 * Every frame the main sketch does:
 *   zone.clear()
 *   for each card:  zone.addCard(c) or zone.addFacedown(x,y)
 *   zone.draw(...)
 *
 * Card rendering:
 *   We don't render a virtual playing card on top of the physical one
 *   (no rank / suit / value text — that would project graphics onto
 *   the actual card and confuse the camera).  Instead we draw a
 *   BLACK CARD-SHAPED RECT slightly larger than the real card with a
 *   thin gold border around it.  The black fill means the projector
 *   beams nothing onto the physical card — the card shows under
 *   ambient light only — so OpenCV gets a clean image to read from.
 *   The gold border around the rectangle just confirms detection.
 *
 *   First-detection animation: an expanding ring fades out over ~600 ms
 *   when a card is first identified, so the user can see "the system
 *   just locked this card in".
 *
 * Score pill:
 *   Bigger and more prominent than before, with a brief pulse animation
 *   each time the value changes.
 */
class Zone {
  String name;
  int    x, y, w, h;

  ArrayList<Card>    faceUp    = new ArrayList<Card>();
  ArrayList<float[]> faceDown  = new ArrayList<float[]>();

  // Score-change pulse animation
  int lastScoreShown    = Integer.MIN_VALUE;
  int scoreChangedAtMs  = 0;

  // Card outline dimensions (slightly larger than a real card to
  // ensure the black rect fully covers the physical card under
  // small alignment errors).  Standard playing-card aspect 5 : 7.
  final float CARD_W_PX = 215;
  final float CARD_H_PX = 300;

  Zone(String name, int x, int y, int w, int h) {
    this.name = name;
    this.x = x; this.y = y; this.w = w; this.h = h;
  }

  void clear() {
    faceUp.clear();
    faceDown.clear();
  }

  void addCard(Card c)                 { faceUp.add(c); }
  void addFacedown(float fx, float fy) { faceDown.add(new float[]{fx, fy}); }

  int totalCards() { return faceUp.size() + faceDown.size(); }

  /** Blackjack total with soft-ace handling. */
  int score() {
    int total = 0;
    int aces  = 0;
    for (Card c : faceUp) {
      if (c.isAce()) { aces++; total += 11; }
      else           total += c.baseValue();
    }
    while (total > 21 && aces > 0) {
      total -= 10;
      aces--;
    }
    return total;
  }

  boolean isBust()      { return score() > 21; }
  boolean isBlackjack() { return faceUp.size() == 2 && score() == 21 && faceDown.size() == 0; }

  // ── Rendering ────────────────────────────────────────────
  void draw(boolean hideOneCard) {
    drawBoundary();
    drawWatermark();
    drawZoneTag();

    int i = 0;
    for (Card c : faceUp) {
      drawCard(c, hideOneCard && i == 0);
      i++;
    }
    for (float[] fd : faceDown) drawFacedown(fd[0], fd[1]);

    drawScore(hideOneCard);
  }

  // ── Projected game boundary ─────────────────────────────
  // The whole zone breathes — the soft glow + corner brackets
  // brighten and dim on a slow 3.5 s cycle.  A very faint warm wash
  // inside the boundary gives the play area an "aura" feel without
  // washing out the green felt.
  void drawBoundary() {
    pushStyle();
    rectMode(CORNER);

    float phase   = (millis() % 3500) / 3500.0;
    float breathe = 0.55 + 0.45 * sin(phase * TWO_PI);

    float bx = x + 14;
    float by = y + 14;
    float bw = w - 28;
    float bh = h - 28;

    // ── Soft outer glow — wider and breathier than before ──
    noFill();
    for (int k = 22; k >= 2; k -= 2) {
      stroke(255, 235, 140, (int)(11 * breathe + 3));
      strokeWeight(k);
      rect(bx, by, bw, bh, 20);
    }

    // ── Faint warm aura inside the boundary ──
    noStroke();
    fill(255, 220, 140, (int)(8 * breathe + 4));
    rect(bx, by, bw, bh, 20);

    // ── Crisp main line ──
    noFill();
    stroke(255, 235, 140, 220);
    strokeWeight(2);
    rect(bx, by, bw, bh, 20);

    // ── Gold corner brackets — pulse on the same breath ──
    int bracketAlpha = (int)(245 * (0.78 + 0.22 * sin(phase * TWO_PI)));
    stroke(255, 215, 70, bracketAlpha);
    strokeWeight(5);
    float L = 54;
    line(bx,        by,        bx + L,    by);        line(bx,        by,        bx,        by + L);
    line(bx + bw,   by,        bx + bw-L, by);        line(bx + bw,   by,        bx + bw,   by + L);
    line(bx + bw,   by + bh,   bx + bw-L, by + bh);   line(bx + bw,   by + bh,   bx + bw,   by + bh-L);
    line(bx,        by + bh,   bx + L,    by + bh);   line(bx,        by + bh,   bx,        by + bh-L);

    // Tiny gold dots inside each bracket to anchor them visually
    noStroke();
    fill(255, 215, 70, bracketAlpha);
    ellipse(bx + 18,        by + 18,        6, 6);
    ellipse(bx + bw - 18,   by + 18,        6, 6);
    ellipse(bx + bw - 18,   by + bh - 18,   6, 6);
    ellipse(bx + 18,        by + bh - 18,   6, 6);

    popStyle();
  }

  void drawWatermark() {
    // Slow alpha breath on the giant zone label too
    float phase   = (millis() % 4200) / 4200.0;
    float breathe = 0.65 + 0.35 * sin(phase * TWO_PI);
    pushStyle();
    fill(255, 255, 255, (int)(28 * breathe));
    textAlign(CENTER, CENTER);
    textSize(150);
    text(name, x + w/2, y + h/2);
    popStyle();
  }

  void drawZoneTag() {
    pushStyle();
    rectMode(CENTER);
    noStroke();
    fill(0, 0, 0, 200);
    rect(x + 80, y + 36, 130, 26, 6);
    fill(255, 215, 70);
    textAlign(CENTER, CENTER);
    textSize(14);
    text(name, x + 80, y + 36);
    popStyle();
  }

  // ── Card rendering ───────────────────────────────────────
  // Layered look (toned down — minimal halo, dark grey fill):
  //   1. Soft drop shadow
  //   2. Very subtle gold aura (low alpha, smaller radius)
  //   3. Dark grey core — not pure black, gives the card a
  //      visible silhouette without being a stark void
  //   4. Thin gold border
  //   5. Commit ring (fades over 700 ms)
  void drawCard(Card c, boolean hidden) {
    pushStyle();
    rectMode(CENTER);

    if (hidden) {
      drawFacedown(c.x, c.y);
      popStyle();
      return;
    }

    // 1) Drop shadow — subtle
    noStroke();
    fill(0, 70);
    rect(c.x + 5, c.y + 7, CARD_W_PX, CARD_H_PX, 16);

    // 2) Subtle gold aura — fewer rings, lower alpha, tighter radius
    noStroke();
    for (int k = 22; k >= 4; k -= 3) {
      int a = (int)(1 + (22 - k) * 0.32);   // ~7 max alpha
      fill(255, 215, 70, a);
      rect(c.x, c.y, CARD_W_PX + k * 2, CARD_H_PX + k * 2, 16 + k);
    }

    // 3) Dark grey core (NOT pure black — gives a soft silhouette)
    fill(35, 35, 45);
    rect(c.x, c.y, CARD_W_PX, CARD_H_PX, 16);

    // 4) Thin gold border
    noFill();
    stroke(255, 215, 70, 210);
    strokeWeight(2.5);
    rect(c.x, c.y, CARD_W_PX, CARD_H_PX, 16);

    // 5) Commit ring (fades over 700 ms)
    int age = millis() - c.firstSeenMs;
    if (age < 700) {
      float t = age / 700.0;
      float r = lerp(80, CARD_W_PX * 1.1, t);
      int   a = (int)(210 * (1 - t));
      noFill();
      stroke(255, 230, 110, a);
      strokeWeight(3);
      ellipse(c.x, c.y, r * 2, r * 2);
    }

    popStyle();
  }

  void drawFacedown(float fx, float fy) {
    pushStyle();
    rectMode(CENTER);

    // Drop shadow
    noStroke();
    fill(0, 70);
    rect(fx + 5, fy + 7, CARD_W_PX, CARD_H_PX, 16);

    // Subtle silver-blue aura — toned way down
    noStroke();
    for (int k = 22; k >= 4; k -= 3) {
      int a = (int)(1 + (22 - k) * 0.30);
      fill(160, 180, 220, a);
      rect(fx, fy, CARD_W_PX + k * 2, CARD_H_PX + k * 2, 16 + k);
    }

    // Dark grey core (consistent with face-up)
    fill(35, 35, 45);
    rect(fx, fy, CARD_W_PX, CARD_H_PX, 16);

    // Silver-blue border
    noFill();
    stroke(180, 200, 230, 200);
    strokeWeight(2.5);
    rect(fx, fy, CARD_W_PX, CARD_H_PX, 16);

    popStyle();
  }

  // ── Score — typography on the felt, no box ─────────────
  // Big number sits directly on the green background.  A multi-pass
  // soft black drop shadow keeps it readable.  Color carries state:
  //   normal     → off-white
  //   blackjack  → gold
  //   bust       → red
  void drawScore(boolean hidingHole) {
    int s    = score();
    int down = faceDown.size();

    // Pulse on score change
    if (s != lastScoreShown) {
      lastScoreShown   = s;
      scoreChangedAtMs = millis();
    }
    int   sinceChange = millis() - scoreChangedAtMs;
    float pulse = 1.0;
    if (sinceChange < 420) {
      float t = sinceChange / 420.0;
      pulse = 1.0 + sin(t * PI) * 0.20;
    }

    int sx = x + w - 130;
    int sy = (name.equals("DEALER")) ? y + 92 : y + h - 100;

    pushStyle();
    pushMatrix();
    translate(sx, sy);
    scale(pulse);
    textAlign(CENTER, CENTER);

    // ── Header label ──
    // Soft shadow
    fill(0, 150);
    textSize(16);
    text(name + " TOTAL", 2, -42 + 2);
    // Foreground
    fill(255, 220, 90, 235);
    text(name + " TOTAL", 0, -42);

    // ── Big number ──
    String label = "" + s;
    if (hidingHole)         label += " + ?";
    else if (down > 0)      label += "  +" + down + "?";

    textSize(86);
    // Multi-pass soft drop shadow for readability against felt
    fill(0, 110);
    text(label, 4, 16 + 4);
    fill(0, 90);
    text(label, 3, 16 + 3);

    // Foreground colour by state
    if      (isBust())       fill(235, 110, 110);
    else if (isBlackjack())  fill(255, 220,  90);
    else                     fill(245, 245, 235);
    text(label, 0, 16);

    popMatrix();
    popStyle();
  }
}
