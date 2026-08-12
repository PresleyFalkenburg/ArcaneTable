// =============================================
//  Calibration.pde  —  REMOVED
// =============================================
//  The 4-point homography calibration that used to live here was
//  replaced by a much simpler scheme:
//
//    The Python detector (CardDetector2.py) defines the GAME SPACE
//    with 4 mouse clicks in the camera view at startup, then warps
//    every camera frame to a fixed 1280×720 rectangle.  All card
//    coordinates sent over OSC are already in that rectangle, which
//    matches this Processing window 1:1 — no further calibration in
//    the sketch is needed.
//
//  This file is intentionally left as a comment-only stub so the
//  sketch folder layout stays stable and old references in version
//  control / docs still resolve.  It contributes no code.
// =============================================
