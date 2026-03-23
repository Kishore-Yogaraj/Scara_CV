"""
Benchy Detector — Real-World Coordinate Overlay
-------------------------------------------------
Detects red and blue objects using tuned HSV ranges, transforms each
detected centroid into the robot frame (mm) via a precomputed homography,
and displays the live annotated feed.

Usage:
    python detect.py                           # webcam index 0
    python detect.py --camera 1                # different camera index
    python detect.py --source image.jpg        # static image
    python detect.py --source video.mp4        # video file
    python detect.py --homography cal.json     # custom homography path
    python detect.py --hsv hsv_config.json     # custom HSV config path

Controls:
    Q / ESC  — quit
"""

import cv2
import numpy as np
import json
import argparse
import sys
from pathlib import Path


# ── Contour filtering ─────────────────────────────────────────────────────────
MIN_AREA     = 200
MAX_AREA     = 80000
MIN_SOLIDITY = 0.25

# ── Morphological kernel ──────────────────────────────────────────────────────
MORPH_KERNEL  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLOSE_KERNEL  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_homography(path: Path) -> np.ndarray:
    with open(path) as f:
        data = json.load(f)
    H = np.array(data["homography_matrix"], dtype=np.float64)
    res = data["metadata"]["image_resolution"]
    print(f"[Detector] Homography loaded from '{path}'  "
          f"(calibrated at {res[0]}×{res[1]}, "
          f"mean reproj error {data['metadata']['reprojection_error_mm']['mean']:.3f} mm)")
    return H


def load_hsv_config(path: Path) -> dict:
    with open(path) as f:
        cfg = json.load(f)
    print(f"[Detector] HSV config loaded from '{path}'")
    return cfg


def load_intrinsics():
    cam_path  = Path("intrinsics/camera_matrix.npy")
    dist_path = Path("intrinsics/dist_coeffs.npy")
    if cam_path.exists() and dist_path.exists():
        K    = np.load(str(cam_path))
        dist = np.load(str(dist_path))
        print("[Detector] Camera intrinsics loaded — undistortion active.")
        return K, dist
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Homography transform
# ─────────────────────────────────────────────────────────────────────────────

def pixel_to_world(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Map a single pixel (u, v) → robot-frame (X_mm, Y_mm)."""
    pt = H @ np.array([u, v, 1.0], dtype=np.float64)
    return pt[0] / pt[2], pt[1] / pt[2]


def world_to_pixel(H_inv: np.ndarray, X: float, Y: float) -> tuple[int, int]:
    """Map a robot-frame point (X_mm, Y_mm) → pixel (u, v)."""
    pt = H_inv @ np.array([X, Y, 1.0], dtype=np.float64)
    return int(pt[0] / pt[2]), int(pt[1] / pt[2])


# ─────────────────────────────────────────────────────────────────────────────
# Mask builders  (identical logic to hsv_tuner.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_red_mask(hsv: np.ndarray, cfg: dict) -> np.ndarray:
    r  = cfg["red"]
    m1 = cv2.inRange(hsv, np.array(r["low1"]), np.array(r["high1"]))
    m2 = cv2.inRange(hsv, np.array(r["low2"]), np.array(r["high2"]))
    mask = cv2.bitwise_or(m1, m2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL)


def build_blue_mask(hsv: np.ndarray, cfg: dict) -> np.ndarray:
    b    = cfg["blue"]
    mask = cv2.inRange(hsv, np.array(b["low"]), np.array(b["high"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Contour helpers  (identical logic to hsv_tuner.py)
# ─────────────────────────────────────────────────────────────────────────────

def filter_contours(contours):
    valid = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA < area < MAX_AREA):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area == 0:
            continue
        if area / hull_area >= MIN_SOLIDITY:
            valid.append(c)
    return valid


def get_centroid(c) -> tuple[int, int]:
    M = cv2.moments(c)
    if M["m00"] == 0:
        return 0, 0
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_origin_crosshair(frame: np.ndarray, H_inv: np.ndarray):
    """
    Project the robot-frame origin (0, 0) back to pixel space and draw a
    crosshair so the user can visually verify alignment.
    """
    ox, oy = world_to_pixel(H_inv, 0.0, 0.0)
    h, w   = frame.shape[:2]

    # Only draw if the origin projects inside (or close to) the frame
    if not (-50 < ox < w + 50 and -50 < oy < h + 50):
        return

    arm = 18
    thick_outer = 3
    thick_inner = 1

    # Shadow for contrast
    cv2.line(frame, (ox - arm, oy), (ox + arm, oy), (0, 0, 0), thick_outer, cv2.LINE_AA)
    cv2.line(frame, (ox, oy - arm), (ox, oy + arm), (0, 0, 0), thick_outer, cv2.LINE_AA)
    # White crosshair
    cv2.line(frame, (ox - arm, oy), (ox + arm, oy), (255, 255, 255), thick_inner, cv2.LINE_AA)
    cv2.line(frame, (ox, oy - arm), (ox, oy + arm), (255, 255, 255), thick_inner, cv2.LINE_AA)
    # Small filled circle at centre
    cv2.circle(frame, (ox, oy), 3, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(frame, "origin", (ox + 6, oy - 6),
                FONT, 0.38, (0, 0, 0),       2, cv2.LINE_AA)
    cv2.putText(frame, "origin", (ox + 6, oy - 6),
                FONT, 0.38, (255, 255, 255),  1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, mask: np.ndarray,
                    H: np.ndarray, color_bgr: tuple, label: str):
    """
    Find contours in mask, project centroids to world frame, and annotate.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = filter_contours(contours)

    for i, c in enumerate(valid):
        cx, cy = get_centroid(c)

        # ── Rotated bounding box ───────────────────────────────────────────
        rect    = cv2.minAreaRect(c)
        angle   = rect[2]          # degrees, OpenCV convention
        box_pts = cv2.boxPoints(rect).astype(np.int32)

        cv2.drawContours(frame, [box_pts], 0, color_bgr, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, color_bgr, -1, cv2.LINE_AA)

        # ── Orientation line ───────────────────────────────────────────────
        length = 35
        rad    = np.deg2rad(angle)
        x2     = int(cx + length * np.cos(rad))
        y2     = int(cy + length * np.sin(rad))
        cv2.line(frame, (cx, cy), (x2, y2), (255, 255, 255), 2, cv2.LINE_AA)

        # ── Pixel → world ──────────────────────────────────────────────────
        X_mm, Y_mm = pixel_to_world(H, cx, cy)

        # ── Annotation text ────────────────────────────────────────────────
        tag = f"{label} #{i+1}  ({X_mm:+.1f}, {Y_mm:+.1f}) mm  {angle:.1f}\xb0"
        tx, ty = cx + 10, cy - 10

        # Shadow pass for legibility
        cv2.putText(frame, tag, (tx, ty), FONT, 0.44, (0, 0, 0),      2, cv2.LINE_AA)
        cv2.putText(frame, tag, (tx, ty), FONT, 0.44, color_bgr,       1, cv2.LINE_AA)

    return len(valid)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Benchy Detector with World-Frame Coordinates")
    parser.add_argument("--source",     type=str,   default=None,
                        help="Image or video path. Omit to use webcam.")
    parser.add_argument("--camera",     type=int,   default=0,
                        help="Webcam device index (default 0).")
    parser.add_argument("--homography", type=str,   default="homography.json",
                        help="Path to homography JSON (default: homography.json).")
    parser.add_argument("--hsv",        type=str,   default="hsv_config.json",
                        help="Path to HSV config JSON (default: hsv_config.json).")
    args = parser.parse_args()

    # ── Load calibration data ──────────────────────────────────────────────
    H     = load_homography(Path(args.homography))
    H_inv = np.linalg.inv(H)
    cfg   = load_hsv_config(Path(args.hsv))
    K, dist = load_intrinsics()

    # ── Source setup ───────────────────────────────────────────────────────
    is_image = False
    cap      = None

    if args.source:
        ext = Path(args.source).suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".bmp"):
            static_frame = cv2.imread(args.source)
            if static_frame is None:
                sys.exit(f"[Detector] Cannot read image: {args.source}")
            is_image = True
        else:
            cap = cv2.VideoCapture(args.source)
    else:
        cap = cv2.VideoCapture(args.camera)

    if not is_image and (cap is None or not cap.isOpened()):
        sys.exit(f"[Detector] Cannot open video source.")

    WIN = "[ Benchy Detector ]"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    print("\n[Detector] Running.  Q / ESC to quit.\n")

    while True:
        # ── Grab frame ─────────────────────────────────────────────────────
        if is_image:
            frame = static_frame.copy()
        else:
            ret, frame = cap.read()
            if not ret:
                print("[Detector] End of source.")
                break

        # ── Undistort ──────────────────────────────────────────────────────
        if K is not None:
            frame = cv2.undistort(frame, K, dist)

        # ── Build masks ────────────────────────────────────────────────────
        hsv       = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red_mask  = build_red_mask(hsv,  cfg)
        blue_mask = build_blue_mask(hsv, cfg)

        display = frame.copy()

        # ── Origin crosshair ───────────────────────────────────────────────
        draw_origin_crosshair(display, H_inv)

        # ── Detections ─────────────────────────────────────────────────────
        n_red  = draw_detections(display, red_mask,  H, (40,  40,  220), "Red")
        n_blue = draw_detections(display, blue_mask, H, (200, 100,  20), "Blue")

        # ── Minimal HUD ────────────────────────────────────────────────────
        hud = f"Red: {n_red}  Blue: {n_blue}  |  Q = quit"
        cv2.putText(display, hud, (8, 20), FONT, 0.48, (0,   0,   0),   2, cv2.LINE_AA)
        cv2.putText(display, hud, (8, 20), FONT, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.imshow(WIN, display)

        key = cv2.waitKey(1 if not is_image else 30) & 0xFF
        if key in (ord('q'), 27):
            break

    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("[Detector] Done.")


if __name__ == "__main__":
    main()