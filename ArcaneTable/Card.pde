/**
 * Card — a single identified playing card on the table.
 *
 * id format: "king_of_hearts"  →  rank="king", suit="hearts"
 * (Demo ids may have a random suffix like "king_of_hearts_473" —
 *  the parser ignores anything past the suit.)
 */
class Card {
  String id;
  String rank;           // "king", "ace", "two", ...
  String suit;           // "hearts", "spades", ...
  float  x, y;           // window coords (already mapped)
  int    firstSeenMs;    // timestamp of first detection

  // (Identity-change debounce now lives in CardDetector2.py's Slot
  // tracker — Processing receives an already-debounced OSC stream.)

  Card(String id, float x, float y) {
    this.id = id;
    this.x  = x;
    this.y  = y;
    this.firstSeenMs = millis();
    parseId(id);
  }

  void parseId(String id) {
    int oi = id.indexOf("_of_");
    if (oi < 0) { rank = id; suit = "?"; return; }

    rank = id.substring(0, oi);
    String rest = id.substring(oi + 4);
    int nextUnderscore = rest.indexOf('_');
    suit = (nextUnderscore < 0) ? rest : rest.substring(0, nextUnderscore);
  }

  boolean isAce() { return rank.equals("ace"); }

  /** Blackjack face value; aces default to 11 (soft). */
  int baseValue() {
    if (rank.equals("ace"))   return 11;
    if (rank.equals("two"))   return 2;
    if (rank.equals("three")) return 3;
    if (rank.equals("four"))  return 4;
    if (rank.equals("five"))  return 5;
    if (rank.equals("six"))   return 6;
    if (rank.equals("seven")) return 7;
    if (rank.equals("eight")) return 8;
    if (rank.equals("nine"))  return 9;
    if (rank.equals("ten") || rank.equals("jack") ||
        rank.equals("queen") || rank.equals("king")) return 10;
    return 0;
  }

  /** Shorthand display label, e.g. "KH" or "10S" */
  String shortLabel() {
    String r;
    if      (rank.equals("ace"))   r = "A";
    else if (rank.equals("two"))   r = "2";
    else if (rank.equals("three")) r = "3";
    else if (rank.equals("four"))  r = "4";
    else if (rank.equals("five"))  r = "5";
    else if (rank.equals("six"))   r = "6";
    else if (rank.equals("seven")) r = "7";
    else if (rank.equals("eight")) r = "8";
    else if (rank.equals("nine"))  r = "9";
    else if (rank.equals("ten"))   r = "10";
    else if (rank.equals("jack"))  r = "J";
    else if (rank.equals("queen")) r = "Q";
    else if (rank.equals("king"))  r = "K";
    else r = "?";

    String s;
    if      (suit.equals("hearts"))   s = "H";
    else if (suit.equals("diamonds")) s = "D";
    else if (suit.equals("spades"))   s = "S";
    else if (suit.equals("clubs"))    s = "C";
    else s = "?";

    return r + s;
  }

  boolean isRed() {
    return suit.equals("hearts") || suit.equals("diamonds");
  }
}
