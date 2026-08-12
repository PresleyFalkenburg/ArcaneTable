/**
 * Blackjack — game state machine & rules.
 *
 * States:
 *   IDLE         — waiting for the human dealer to start a new round
 *   DEALING      — first 4 cards being placed
 *                  (2 player face-up, 1 dealer face-up, 1 dealer face-down)
 *   PLAYER_TURN  — player may HIT (place a new card) or STAND (press S)
 *   DEALER_TURN  — dealer reveals hole card & hits until ≥17
 *   RESOLVED     — outcome shown; press R to reset, D to deal again
 *
 * ── Robustness to brief mis-classifications ───────────────────────
 *   A card whose identity flickers (e.g. King → Three → King within a
 *   couple of frames) used to risk firing phantom state changes
 *   (PLAYER BUST!) before the read settled.  Two layers of defence:
 *
 *   1) Slot identity freeze (Python side, CardDetector2.py): once a
 *      card has been committed for SWAP_GRACE_S (~2 s), its identity
 *      can no longer change for the rest of the round.
 *
 *   2) Transition hold (this file): every AUTOMATIC state change must
 *      satisfy its trigger continuously for TRANSITION_HOLD_MS before
 *      it actually fires.  Manual transitions (deal / stand / reset)
 *      are not held — they're explicit user actions.
 */
class Blackjack {

  // State constants
  static final int IDLE        = 0;
  static final int DEALING     = 1;
  static final int PLAYER_TURN = 2;
  static final int DEALER_TURN = 3;
  static final int RESOLVED    = 4;

  // Auto-transition trigger must be stable for this long before firing
  final int TRANSITION_HOLD_MS = 400;

  int    state   = IDLE;
  String outcome = "";

  // Pending automatic transition
  int    pendingState   = -1;
  String pendingOutcome = "";
  int    pendingSince   = 0;

  // Timestamp the round became RESOLVED — drives the outcome animation
  // in ArcaneTable.pde (particle burst + pulsing banner).
  int    outcomeShownAtMs = 0;

  Zone dealer, player;

  Blackjack(Zone d, Zone p) { dealer = d; player = p; }

  // ── External actions ─────────────────────────────────────
  void deal() {
    state   = DEALING;
    outcome = "";
    clearPending();
    println("[GAME] New round — deal cards");
  }

  void stand() {
    if (state == PLAYER_TURN) {
      state = DEALER_TURN;
      clearPending();
      println("[GAME] Player stands  (total=" + player.score() + ")");
    } else if (state == DEALER_TURN && dealer.score() >= 17) {
      resolve();
    }
  }

  void reset() {
    state   = IDLE;
    outcome = "";
    clearPending();
    println("[GAME] Reset");
  }

  /** Called whenever a new card id appears on the table. */
  void onCardFlipped(Card c) { }

  // ── Per-frame update ─────────────────────────────────────
  void update() {
    switch (state) {

      case DEALING:
        if (player.faceUp.size() >= 2 && dealer.totalCards() >= 2) {
          if (player.isBlackjack())
            requestTransition(RESOLVED, "PLAYER BLACKJACK!");
          else
            requestTransition(PLAYER_TURN, "");
        } else {
          clearPending();   // condition not met → cancel any pending
        }
        break;

      case PLAYER_TURN:
        if (player.isBust())
          requestTransition(RESOLVED, "PLAYER BUST — DEALER WINS");
        else
          clearPending();
        break;

      case DEALER_TURN:
        if (dealer.isBust())
          requestTransition(RESOLVED, "DEALER BUST — PLAYER WINS");
        else if (dealer.score() >= 17)
          requestTransition(RESOLVED, computeFinalOutcome());
        else
          clearPending();
        break;
    }
  }

  // ── Transition hold ──────────────────────────────────────
  // Only commits to `next` once the same transition has been requested
  // for ≥ TRANSITION_HOLD_MS uninterruptedly.  A change in the desired
  // next state, OR the trigger going away, resets the timer.
  void requestTransition(int next, String nextOutcome) {
    if (next == state) {
      clearPending();
      return;
    }
    if (pendingState == next) {
      if (millis() - pendingSince >= TRANSITION_HOLD_MS) {
        boolean enteringResolved = (next == RESOLVED && state != RESOLVED);
        state   = next;
        outcome = nextOutcome;
        if (enteringResolved) outcomeShownAtMs = millis();
        clearPending();
        println("[GAME] -> " + stateName(state) +
                (outcome.length() > 0 ? "  (" + outcome + ")" : ""));
      }
    } else {
      pendingState   = next;
      pendingOutcome = nextOutcome;
      pendingSince   = millis();
    }
  }

  void clearPending() {
    pendingState = -1;
    pendingOutcome = "";
  }

  // ── Outcome ──────────────────────────────────────────────
  void resolve() {
    state            = RESOLVED;
    outcome          = computeFinalOutcome();
    outcomeShownAtMs = millis();
    clearPending();
    println("[GAME] " + outcome);
  }

  String computeFinalOutcome() {
    int p = player.score();
    int d = dealer.score();
    if      (d > 21)  return "DEALER BUST — PLAYER WINS";
    else if (p > 21)  return "PLAYER BUST — DEALER WINS";
    else if (p > d)   return "PLAYER WINS  (" + p + " vs " + d + ")";
    else if (p < d)   return "DEALER WINS  (" + d + " vs " + p + ")";
    else              return "PUSH  (both " + p + ")";
  }

  // ── UI helpers ───────────────────────────────────────────
  boolean isResolved() { return state == RESOLVED; }

  /** True only while the round is in active play.  IDLE and RESOLVED
   *  return false — used by the main sketch to gate camera detection
   *  so the system isn't reading silhouettes between rounds. */
  boolean isPlaying() {
    return state == DEALING
        || state == PLAYER_TURN
        || state == DEALER_TURN;
  }

  boolean hideDealerHole() {
    return state == DEALING || state == PLAYER_TURN;
  }

  String stateName(int s) {
    switch (s) {
      case IDLE:        return "IDLE";
      case DEALING:     return "DEALING";
      case PLAYER_TURN: return "PLAYER_TURN";
      case DEALER_TURN: return "DEALER_TURN";
      case RESOLVED:    return "RESOLVED";
    }
    return "?";
  }

  String statusMessage() {
    switch (state) {
      case IDLE:
        return "Press  D  to deal a new round";
      case DEALING:
        return "Dealing…  need " +
               max(0, 2 - player.faceUp.size()) + " more player, " +
               max(0, 2 - dealer.totalCards()) + " more dealer";
      case PLAYER_TURN:
        if (player.score() == 21) return "PLAYER 21 — press S to stand";
        return "PLAYER TURN  —  HIT (place card) or STAND (S)";
      case DEALER_TURN:
        if (dealer.score() < 17)
          return "DEALER must HIT  (total " + dealer.score() + ", needs ≥17)";
        return "DEALER stands at " + dealer.score();
      case RESOLVED:
        return "Round over  —  press R to reset, D to deal again";
    }
    return "";
  }
}
