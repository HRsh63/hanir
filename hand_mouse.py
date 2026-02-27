"""
Hand Mouse Controller v5
========================
Uses MediaPipe Tasks API (mediapipe 0.10.30+, Python 3.13 compatible)
Auto-downloads the required hand_landmarker.task model on first run.

Gestures:
  - Index finger up only          → Move cursor
  - Index finger quick flinch     → Left click (hand must be still)
  - Index + Middle fold together  → Right click
  - Fingers UP   + thumb down→up stroke → Scroll UP   (1 stroke = 1 unit)
  - Fingers DOWN + thumb up→down stroke → Scroll DOWN (1 stroke = 1 unit)
"""

import cv2
import pyautogui
import numpy as np
import time
import math
import os
import sys
import ssl
import urllib.request
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
#  MediaPipe Tasks API
# ─────────────────────────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
except ImportError as e:
    print(f"\n[ERROR] mediapipe not installed: {e}")
    print("Run:  pip install mediapipe")
    input("\nPress Enter to exit...")
    sys.exit(1)

# ─────────────────────────────────────────────
#  Configuration — tweak these if needed
# ─────────────────────────────────────────────
CAM_INDEX          = 0
FRAME_W, FRAME_H   = 640, 480
SMOOTH_FACTOR      = 4          # Slightly higher to handle extreme sensitivity without shake
CLICK_COOLDOWN     = 0.4        # seconds between clicks
TILT_THRESHOLD     = 0.08
SCROLL_UNITS       = 3          # pyautogui scroll units per thumb stroke
STROKE_MIN_PX      = 28         # min thumb travel (px) to register a scroll stroke
STROKE_DEBOUNCE    = 0.15

# Flinch (left-click) detection
FLINCH_DOWN_PX     = 16         # min downward pixel travel to count as a click
WRIST_STABLE_PX    = 22         # max wrist movement (px) to consider hand "still"

# Swipe detection (3-finger tab switch)
SWIPE_THRESHOLD    = 50         # Reduced to 50 for easier triggering
SWIPE_COOLDOWN     = 0.6        # seconds between swipes

# Hand landmark connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),(0,17),
]

# Model file path (same folder as this script)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Download URLs (tried in order until one works)
MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "https://huggingface.co/datasets/google/mediapipe-models/resolve/main/hand_landmarker/float16/hand_landmarker.task",
]

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0

SCREEN_W, SCREEN_H = pyautogui.size()

# ─────────────────────────────────────────────
#  Model auto-downloader
# ─────────────────────────────────────────────
def download_model():
    """Download hand_landmarker.task, trying multiple URLs with SSL fallback."""
    print("\n[INFO] hand_landmarker.task not found — downloading (~29 MB)...")

    # SSL context with verification disabled (handles corporate/ISP SSL interception)
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode    = ssl.CERT_NONE

    for i, url in enumerate(MODEL_URLS, 1):
        print(f"\n[INFO] Trying URL {i}/{len(MODEL_URLS)}: {url}")
        tmp_path = MODEL_PATH + ".tmp"
        try:
            def _progress(blocks, block_size, total):
                downloaded = blocks * block_size
                if total > 0:
                    pct = min(downloaded / total * 100, 100)
                    bar = int(pct / 2)
                    print(f"\r  [{'#'*bar}{' '*(50-bar)}] {pct:5.1f}%", end="", flush=True)

            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=ssl_ctx)
            )
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, tmp_path, _progress)
            print()

            # Verify it's a real file (not an HTML error page)
            if os.path.getsize(tmp_path) < 100_000:
                print(f"  [WARN] File too small ({os.path.getsize(tmp_path)} bytes) — skipping.")
                os.remove(tmp_path)
                continue

            os.rename(tmp_path, MODEL_PATH)
            print(f"\n[OK] Model saved to: {MODEL_PATH}\n")
            return True

        except Exception as e:
            print(f"\n  [WARN] Failed: {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # All URLs failed
    print("\n[ERROR] Could not download the model file automatically.")
    print("\nPlease download it manually:")
    print(f"  URL:  {MODEL_URLS[0]}")
    print(f"  Save as: {MODEL_PATH}")
    input("\nPress Enter to exit...")
    return False


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def lm_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def dist_px(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def smooth(cur, tgt, f):
    return cur + (tgt - cur) / f

def draw_hand(overlay, lms, w, h):
    pts = [lm_px(l, w, h) for l in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(overlay, pts[a], pts[b], (80, 200, 120), 2)
    for i, p in enumerate(pts):
        r = 7 if i in (4, 8, 12) else 4
        cv2.circle(overlay, p, r, (255,255,255), -1)
        cv2.circle(overlay, p, r, (0,160,80), 1)


# ─────────────────────────────────────────────
#  Scroll Stroke Detector
# ─────────────────────────────────────────────
class StrokeDetector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.start_y = self.peak_y = self.prev_y = None
        self.last_t  = 0
        self.active  = False

    def update(self, y, direction, now) -> int:
        if self.prev_y is None:
            self.prev_y = self.start_y = self.peak_y = y
            self.active = True
            return 0
        dy = y - self.prev_y
        self.prev_y = y
        if not self.active:
            self.start_y = self.peak_y = y
            self.active = True
            return 0
        units = 0
        if direction == 'up':
            if y < self.peak_y: self.peak_y = y
            if (self.start_y - self.peak_y) >= STROKE_MIN_PX and dy > 2:
                if (now - self.last_t) > STROKE_DEBOUNCE:
                    units = 1; self.last_t = now
                self.start_y = self.peak_y = y
        else:
            if y > self.peak_y: self.peak_y = y
            if (self.peak_y - self.start_y) >= STROKE_MIN_PX and dy < -2:
                if (now - self.last_t) > STROKE_DEBOUNCE:
                    units = 1; self.last_t = now
                self.start_y = self.peak_y = y
        return units


# ─────────────────────────────────────────────
#  Flinch Detector  (left click)
# ─────────────────────────────────────────────
class FlinchDetector:
    def __init__(self):
        self.wrist_hist   = deque(maxlen=14)
        self.baseline_y   = None
        self.flinch_fired = False

    def reset_baseline(self, y):
        self.baseline_y   = float(y)
        self.flinch_fired = False

    def update(self, tip_y, wrist_xy) -> bool:
        self.wrist_hist.append(wrist_xy)
        if len(self.wrist_hist) < 6:
            self.baseline_y = float(tip_y)
            return False

        xs = [w[0] for w in self.wrist_hist]
        ys = [w[1] for w in self.wrist_hist]
        if max(xs)-min(xs) > WRIST_STABLE_PX or max(ys)-min(ys) > WRIST_STABLE_PX:
            self.baseline_y   = float(tip_y)
            self.flinch_fired = False
            return False

        if self.baseline_y is None:
            self.baseline_y = float(tip_y)
            return False

        if tip_y < self.baseline_y:                          # drift baseline up
            self.baseline_y = self.baseline_y * 0.92 + tip_y * 0.08

        drop = tip_y - self.baseline_y
        if drop > FLINCH_DOWN_PX and not self.flinch_fired:
            self.flinch_fired = True
            return True                                       # ← CLICK!
        if drop < FLINCH_DOWN_PX * 0.4:
            self.flinch_fired = False
        return False


# ─────────────────────────────────────────────
#  Swipe Detector (3-finger tab switching)
# ─────────────────────────────────────────────
class SwipeDetector:
    def __init__(self):
        self.last_swipe_t = 0
        self.start_x   = None
        self.start_t   = 0
        self.fired     = False
        self.progress  = 0.0

    def update(self, x, y, now) -> str:
        """Returns 'left', 'right', 'up', 'down', or None."""
        if self.start_x is None:
            self.start_x = x
            self.start_y = y
            self.start_t = now
            self.fired   = False
            self.progress = 0.0
            return None

        # Reset if gesture held too long without swiping (keeps positions fresh)
        if not self.fired and (now - self.start_t) > 0.8:
            self.start_x = x
            self.start_y = y
            self.start_t = now
            self.progress = 0.0

        if self.fired:
            return None

        dx = x - self.start_x
        dy = y - self.start_y
        
        # Calculate max progress across both axes
        self.progress = min(max(abs(dx), abs(dy)) / SWIPE_THRESHOLD, 1.0)

        if abs(dy) > SWIPE_THRESHOLD and abs(dy) > abs(dx):
            if (now - self.last_swipe_t) > SWIPE_COOLDOWN:
                self.last_swipe_t = now
                self.fired = True
                return 'down' if dy > 0 else 'up'

        if abs(dx) > SWIPE_THRESHOLD:
            if (now - self.last_swipe_t) > SWIPE_COOLDOWN:
                self.last_swipe_t = now
                self.fired = True
                return 'right' if dx > 0 else 'left'
        return None

    def reset(self):
        self.start_x = None
        self.start_y = None
        self.fired   = False
        self.progress = 0.0


# ─────────────────────────────────────────────
#  Gesture State
# ─────────────────────────────────────────────
class GestureState:
    def __init__(self):
        self.prev_x = SCREEN_W // 2
        self.prev_y = SCREEN_H // 2
        self.last_click_time      = 0
        self.last_rclick_time     = 0
        self.twofinger_was_tapped = False
        self.last_win_time        = 0
        self.stroke_detector      = StrokeDetector()
        self.flinch_detector      = FlinchDetector()
        self.swipe_detector       = SwipeDetector()
        self.scroll_mode          = None
        # Shared wrist stability tracker (used by both left and right click)
        self.wrist_history        = deque(maxlen=16)


# ─────────────────────────────────────────────
#  Core gesture processing
# ─────────────────────────────────────────────
def process_hand(lms, img_w, img_h, gs: GestureState, overlay):
    now = time.time()

    wrist     = lm_px(lms[0],  img_w, img_h)
    index_mcp = lm_px(lms[5],  img_w, img_h)
    index_tip = lm_px(lms[8],  img_w, img_h)
    thumb_tip = lm_px(lms[4],  img_w, img_h)

    idx_up    = lms[8].y  < lms[5].y
    mid_up    = lms[12].y < lms[9].y
    ring_up   = lms[16].y < lms[13].y
    pinky_up  = lms[20].y < lms[17].y
    # Thumb tuck is now more lenient: just needs to be closer to MCP relative to extension
    thumb_ext = abs(lms[4].x - lms[2].x) > 0.10

    only_index_up = idx_up and not mid_up and not ring_up and not pinky_up
    two_finger_up = idx_up and mid_up  and not ring_up and not pinky_up
    three_finger_up = idx_up and mid_up and ring_up and not pinky_up
    open_hand       = idx_up and mid_up and ring_up and pinky_up  # Use all 4 fingers (thumb optional)

    # ── Update shared wrist history (used to gate both click types) ──────
    gs.wrist_history.append(wrist)
    if len(gs.wrist_history) >= 8:
        wxs = [w[0] for w in gs.wrist_history]
        wys = [w[1] for w in gs.wrist_history]
        wrist_stable = (max(wxs) - min(wxs) <= WRIST_STABLE_PX and
                        max(wys) - min(wys) <= WRIST_STABLE_PX)
    else:
        wrist_stable = False   # not enough history yet

    # ══ SCROLL (index+middle up + thumb extended) ══════════════════════
    if two_finger_up and thumb_ext:
        idx_tilt  = (lms[8].y  - lms[6].y)  / max(lms[6].y,  0.01)
        mid_tilt  = (lms[12].y - lms[10].y) / max(lms[10].y, 0.01)
        avg_tilt  = (idx_tilt + mid_tilt) / 2

        if avg_tilt < -TILT_THRESHOLD: gs.scroll_mode = 'up'
        elif avg_tilt > TILT_THRESHOLD: gs.scroll_mode = 'down'

        strokes = gs.stroke_detector.update(lms[4].y * img_h, gs.scroll_mode, now)
        color = (50,255,130) if gs.scroll_mode=='up' else (50,130,255)
        arrow = "↑" if gs.scroll_mode=='up' else "↓"
        cv2.putText(overlay, f"SCROLL {arrow}  stroke thumb {arrow}", (10,88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
        cv2.circle(overlay, thumb_tip, 14, color, -1)
        if strokes:
            pyautogui.scroll(SCROLL_UNITS if gs.scroll_mode=='up' else -SCROLL_UNITS)
            cv2.putText(overlay, f"SCROLL {'UP ↑' if gs.scroll_mode=='up' else 'DOWN ↓'}",
                        (10,115), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        return

    # ══ SWIPE (3 fingers up + no thumb) ═══════════════════════════════
    elif three_finger_up:
        curr_x = lms[9].x * img_w
        curr_y = lms[9].y * img_h
        swipe = gs.swipe_detector.update(curr_x, curr_y, now)

        # Visual indicator for swipe progress
        p_w = int(120 * gs.swipe_detector.progress)
        cv2.rectangle(overlay, (10, 100), (130, 108), (50, 50, 50), -1)
        cv2.rectangle(overlay, (10, 100), (10 + p_w, 108), (255, 150, 50), -1)

        cv2.putText(overlay, "3-FINGER SWIPE MODE", (10,88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,150,50), 2)

        if swipe == 'right':
            pyautogui.hotkey('alt', 'tab')
            cv2.putText(overlay, "→ NEXT WINDOW", (150, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        elif swipe == 'left':
            pyautogui.hotkey('alt', 'shift', 'tab')
            cv2.putText(overlay, "← PREV WINDOW", (150, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        return

    # ══ OPEN HAND SWIPE (All Fingers: Minimize/Restore All) ═══════════
    elif open_hand:
        curr_x = lms[9].x * img_w
        curr_y = lms[9].y * img_h
        swipe = gs.swipe_detector.update(curr_x, curr_y, now)

        p_w = int(120 * gs.swipe_detector.progress)
        cv2.rectangle(overlay, (10, 100), (130, 108), (50, 50, 50), -1)
        cv2.rectangle(overlay, (10, 100), (10 + p_w, 108), (0, 255, 255), -1)
        cv2.putText(overlay, "ALL-FINGER SWIPE MODE", (10,88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        if swipe == 'down':
            pyautogui.hotkey('win', 'm')  # Minimize ALL
            cv2.putText(overlay, "MINIMIZE ALL", (150, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            return
        elif swipe == 'up':
            pyautogui.hotkey('win', 'shift', 'm')  # Restore ALL
            cv2.putText(overlay, "RESTORE ALL", (150, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            return
        
        # If hand is held open (with thumb) and not swiping, trigger Windows key
        if thumb_ext and (now - gs.last_win_time) > 1.2:
            pyautogui.press('win')
            gs.last_win_time = now
            cv2.putText(overlay, "WINDOWS KEY ⊞", (10,115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 3)
        return

    else:
        gs.stroke_detector.reset()
        gs.swipe_detector.reset()
        gs.scroll_mode = None
        # No win key text persistent here, but keep it available in Gestures State if needed

    # ══ CURSOR MOVEMENT (only index up) ═══════════════════════════════
    if only_index_up:
        raw_x = np.interp(lms[8].x, [0.40, 0.60], [0, SCREEN_W])
        raw_y = np.interp(lms[8].y, [0.40, 0.60], [0, SCREEN_H])
        gs.prev_x = smooth(gs.prev_x, raw_x, SMOOTH_FACTOR)
        gs.prev_y = smooth(gs.prev_y, raw_y, SMOOTH_FACTOR)
        pyautogui.moveTo(int(gs.prev_x), int(gs.prev_y))
        cv2.circle(overlay, index_tip, 12, (255,255,0), -1)
        cv2.putText(overlay, "MOVE CURSOR", (10,88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)

    # ══ LEFT CLICK — flinch (quick downward flick while wrist still) ══
    in_single = not mid_up and not ring_up and not pinky_up and not thumb_ext
    if in_single and wrist_stable:
        if gs.flinch_detector.update(index_tip[1], wrist):
            if (now - gs.last_click_time) > CLICK_COOLDOWN:
                pyautogui.click()
                gs.last_click_time = now
                cv2.putText(overlay, "LEFT CLICK ✓", (10,115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,220,80), 2)
    else:
        gs.flinch_detector.reset_baseline(index_tip[1])

    # ══ RIGHT CLICK — both index+middle fold down while wrist is still ═
    if two_finger_up and not thumb_ext:
        cv2.putText(overlay, "2-FINGER MODE", (10,88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,100,255), 2)

    both_folded = not idx_up and not mid_up and not ring_up and not pinky_up and not thumb_ext
    if both_folded and wrist_stable:
        if not gs.twofinger_was_tapped and (now - gs.last_rclick_time) > CLICK_COOLDOWN:
            pyautogui.rightClick()
            gs.last_rclick_time = now
            gs.twofinger_was_tapped = True
            cv2.putText(overlay, "RIGHT CLICK ✓", (10,115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,100,255), 2)
    elif not both_folded:
        gs.twofinger_was_tapped = False


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    # Download model if missing
    if not os.path.exists(MODEL_PATH):
        if not download_model():
            sys.exit(1)

    # Build hand detector
    try:
        opts = mp_vision.HandLandmarkerOptions(
            base_options   = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode   = mp_vision.RunningMode.VIDEO,
            num_hands      = 1,
            min_hand_detection_confidence = 0.6,
            min_hand_presence_confidence  = 0.6,
            min_tracking_confidence       = 0.6,
        )
        detector = mp_vision.HandLandmarker.create_from_options(opts)
    except Exception as e:
        print(f"\n[ERROR] Failed to load hand landmarker: {e}")
        print("The model file may be corrupt. Delete hand_landmarker.task and re-run.")
        input("\nPress Enter to exit...")
        sys.exit(1)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        input("Press Enter to exit...")
        sys.exit(1)

    gs         = GestureState()
    start_time = time.time()

    print("\n╔══════════════════════════════════════════════════╗")
    print("║        Hand Mouse Controller  v5.0              ║")
    print("╠══════════════════════════════════════════════════╣")
    print("║  ☝  Index finger up          → Move cursor      ║")
    print("║  ☝  Quick finger flick down  → Left click       ║")
    print("║  ✌  Both fingers fold down   → Right click      ║")
    print("║  ✌↑ + thumb down→up stroke  → Scroll UP  ↑      ║")
    print("║  ✌↓ + thumb up→down stroke  → Scroll DOWN ↓     ║")
    print("║  🖐  3-finger swipe L/R      → Change Tab        ║")
    print("║  🖐↑↓ All-finger swipe U/D    → Minimize/Restore ALL ║")
    print("║  ✋  Full Hand (All Fingers) → Windows Key          ║")
    print("║  Press Q in webcam window to quit               ║")
    print("╚══════════════════════════════════════════════════╝\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Webcam read failed.")
            break

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms  = int((time.time() - start_time) * 1000)
        result = detector.detect_for_video(mp_img, ts_ms)

        overlay = frame.copy()
        hud = frame.copy()
        cv2.rectangle(hud, (0,0), (w,130), (18,18,18), -1)
        cv2.addWeighted(hud, 0.55, overlay, 0.45, 0, overlay)
        cv2.putText(overlay, "Hand Mouse Controller v5", (10,30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (190,190,255), 2)
        cv2.putText(overlay, "Q = quit", (10,56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120,120,120), 1)

        if result.hand_landmarks:
            for hand_lms in result.hand_landmarks:
                draw_hand(overlay, hand_lms, w, h)
                process_hand(hand_lms, w, h, gs, overlay)
        else:
            cv2.putText(overlay, "No hand detected", (10,88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,80,80), 2)

        cv2.imshow("Hand Mouse Controller — Q to quit", overlay)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Bye!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[CRASH] {e}")
        import traceback; traceback.print_exc()
        input("\nPress Enter to exit...")
