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
MAX_AREA     = 80_000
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
# Orientation — robust short-axis angle in robot frame
# ─────────────────────────────────────────────────────────────────────────────

def homography_jacobian(H: np.ndarray, u: float, v: float) -> np.ndarray:
    """
    Compute the 2×2 Jacobian of the homography projection at pixel (u, v).

    For H mapping pixels → world (mm), this gives the local linear map
    from pixel-space direction vectors to robot-frame direction vectors,
    without the translation component.  Correct for perspective distortion
    near the edges of the calibration area.

    Derivation: if p_h = H @ [u,v,1]^T, then
        X = p_h[0]/p_h[2],  Y = p_h[1]/p_h[2]
    Partial derivatives via quotient rule give the 2×2 Jacobian J such that
        d[X,Y] ≈ J @ d[u,v]
    """
    h = H  # 3×3
    w = h[2, 0] * u + h[2, 1] * v + h[2, 2]   # denominator

    # dX/du, dX/dv
    dXdu = (h[0, 0] * w - (h[0, 0] * u + h[0, 1] * v + h[0, 2]) * h[2, 0]) / (w * w)
    dXdv = (h[0, 1] * w - (h[0, 0] * u + h[0, 1] * v + h[0, 2]) * h[2, 1]) / (w * w)

    # dY/du, dY/dv
    dYdu = (h[1, 0] * w - (h[1, 0] * u + h[1, 1] * v + h[1, 2]) * h[2, 0]) / (w * w)
    dYdv = (h[1, 1] * w - (h[1, 0] * u + h[1, 1] * v + h[1, 2]) * h[2, 1]) / (w * w)

    return np.array([[dXdu, dXdv],
                     [dYdu, dYdv]], dtype=np.float64)


def get_orientation(contour, H: np.ndarray, cx: int, cy: int) -> tuple[float, tuple[int, int]]:
    """
    Compute a consistent short-axis orientation angle in robot frame.

    Returns
    -------
    angle_deg : float
        Angle from robot-frame +X axis, CCW positive, in (-180°, +180°].
        Camera is mounted 90° CCW so +X in robot frame runs "up" in the image.
    px_tip : (int, int)
        Pixel coordinate of the orientation line tip for drawing.

    Steps
    -----
    1. minAreaRect → identify the short axis in pixel space.
       OpenCV's `angle` is measured to the edge that goes along `width`.
       If width < height the short side IS width, so its direction is
       already at `angle`; otherwise the short side is height, which is
       perpendicular (+90°).
    2. Build two candidate unit vectors (±short axis) in pixel space.
    3. Map each through the Jacobian → robot-frame direction vectors.
    4. Pick the candidate whose robot-frame Y component is positive
       (tie-breaker: positive-Y convention agreed with user).
    5. atan2 in robot frame → angle from +X axis.
    """
    rect = cv2.minAreaRect(contour)
    (_, _), (w, h), cv_angle_deg = rect

    # ── Step 1: short-axis pixel direction ───────────────────────────────────
    # OpenCV angle is the rotation of the `width` edge from the +x pixel axis.
    # The unit vector along the width edge:
    #   v_width = [cos(angle), sin(angle)]
    # The unit vector along the height edge (perpendicular, +90°):
    #   v_height = [-sin(angle), cos(angle)]
    # Short side is whichever dimension is smaller.
    rad = np.deg2rad(cv_angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)

    if h <= w:
        # width is the short side — its direction vector
        short_px = np.array([ cos_a,  sin_a], dtype=np.float64)
    else:
        # height is the short side — perpendicular to width
        short_px = np.array([-sin_a,  cos_a], dtype=np.float64)

    # ── Step 2: two candidates in pixel space ─────────────────────────────────
    candidate_a =  short_px
    candidate_b = -short_px

    # ── Step 3: map directions through Jacobian at centroid ───────────────────
    J = homography_jacobian(H, float(cx), float(cy))

    robot_a = J @ candidate_a   # 2-vector in mm/px units; direction only matters
    robot_b = J @ candidate_b

    # ── Step 4: pick the candidate with positive robot-frame Y ────────────────
    chosen_px    = candidate_a if robot_a[1] >= 0.0 else candidate_b
    chosen_robot = robot_a     if robot_a[1] >= 0.0 else robot_b

    # ── Step 5: angle from +X axis in robot frame ─────────────────────────────
    angle_deg = float(np.degrees(np.arctan2(chosen_robot[1], chosen_robot[0])))

    # ── Pixel tip for drawing (fixed length in pixel space) ───────────────────
    LINE_LEN = 35
    tip_u = int(cx + LINE_LEN * chosen_px[0])
    tip_v = int(cy + LINE_LEN * chosen_px[1])

    return angle_deg, (tip_u, tip_v)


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
    Orientation is the short-axis angle from robot-frame +X axis, CCW positive.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = filter_contours(contours)

    for i, c in enumerate(valid):
        cx, cy = get_centroid(c)

        # ── Rotated bounding box ───────────────────────────────────────────
        rect    = cv2.minAreaRect(c)
        box_pts = cv2.boxPoints(rect).astype(np.int32)

        cv2.drawContours(frame, [box_pts], 0, color_bgr, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, color_bgr, -1, cv2.LINE_AA)

        # ── Robust orientation ─────────────────────────────────────────────
        angle_deg, tip = get_orientation(c, H, cx, cy)
        cv2.line(frame, (cx, cy), tip, (255, 255, 255), 2, cv2.LINE_AA)

        # ── Pixel → world ──────────────────────────────────────────────────
        X_mm, Y_mm = pixel_to_world(H, cx, cy)

        # ── Annotation text ────────────────────────────────────────────────
        tag = f"{label}#{i+1}({X_mm:+.1f},{Y_mm:+.1f}){angle_deg:+.1f}"
        tx, ty = cx + 10, cy - 10

        # Shadow pass for legibility
        cv2.putText(frame, tag, (tx, ty), FONT, 0.44, (0, 0, 0),   2, cv2.LINE_AA)
        cv2.putText(frame, tag, (tx, ty), FONT, 0.44, color_bgr,    1, cv2.LINE_AA)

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