import cv2
import numpy as np
import glob
import os

# ── Configuration ────────────────────────────────────────────────────────────
CHECKERBOARD = (10, 7)   # inner corners (cols, rows)
SQUARE_SIZE  = 0.02345   # meters
IMAGE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_images")
OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))
# ─────────────────────────────────────────────────────────────────────────────

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 3D object point template (Z=0 plane)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3D points in real world space
imgpoints = []  # 2D points in image plane

image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
if not image_paths:
    print(f"No images found in: {IMAGE_DIR}")
    exit()

print(f"Found {len(image_paths)} images in '{IMAGE_DIR}'")
print("─" * 50)
print("Detecting corners...")
print()

img_shape = None
for fname in image_paths:
    img  = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_shape = gray.shape

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        print(f"  [OK]   {os.path.basename(fname)}")
    else:
        print(f"  [FAIL] {os.path.basename(fname)} - checkerboard not detected")

print()
print(f"Successfully used: {len(imgpoints)} / {len(image_paths)} images")
print("─" * 50)

if len(imgpoints) < 3:
    print("Not enough valid images to calibrate (need at least 3). Exiting.")
    exit()

# ── Run calibration ───────────────────────────────────────────────────────────
print("\nRunning calibration...")
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_shape[::-1], None, None
)

# ── Results ───────────────────────────────────────────────────────────────────
print()
print("═" * 50)
print("  CALIBRATION RESULTS")
print("═" * 50)

print(f"\nRMS Reprojection Error: {ret:.4f} px")
if ret < 0.3:
    print("  → Excellent")
elif ret < 0.5:
    print("  → Good")
elif ret < 1.0:
    print("  → Acceptable (consider removing bad images and re-running)")
else:
    print("  → Poor - check your images for blur, glare, or partial boards")

print("\nCamera Matrix (K):")
print(f"  fx = {K[0,0]:.4f} px  (horizontal focal length)")
print(f"  fy = {K[1,1]:.4f} px  (vertical focal length)")
print(f"  cx = {K[0,2]:.4f} px  (principal point x)")
print(f"  cy = {K[1,2]:.4f} px  (principal point y)")
print()
print(f"  Full matrix:")
print(f"  {K}")

print("\nDistortion Coefficients [k1, k2, p1, p2, k3]:")
print(f"  k1 = {dist[0,0]:+.6f}  (radial)")
print(f"  k2 = {dist[0,1]:+.6f}  (radial)")
print(f"  p1 = {dist[0,2]:+.6f}  (tangential)")
print(f"  p2 = {dist[0,3]:+.6f}  (tangential)")
print(f"  k3 = {dist[0,4]:+.6f}  (radial)")

# ── Per-image reprojection errors ─────────────────────────────────────────────
print("\nPer-image Reprojection Errors:")
per_image_errors = []
for i, (objp_i, imgp_i, rvec, tvec) in enumerate(zip(objpoints, imgpoints, rvecs, tvecs)):
    projected, _ = cv2.projectPoints(objp_i, rvec, tvec, K, dist)
    error = cv2.norm(imgp_i, projected, cv2.NORM_L2) / len(projected)
    per_image_errors.append(error)
    label = os.path.basename(image_paths[i]) if i < len(image_paths) else f"image_{i}"
    flag = "  ← consider removing" if error > 1.0 else ""
    print(f"  {label}: {error:.4f} px{flag}")

# ── Save results ──────────────────────────────────────────────────────────────
K_path    = os.path.join(OUTPUT_DIR, "camera_matrix.npy")
dist_path = os.path.join(OUTPUT_DIR, "dist_coeffs.npy")
np.save(K_path,    K)
np.save(dist_path, dist)
np.savetxt('camera_matrix.txt', K)
np.savetxt('dist_coeffs.txt', dist)

# Load back
K    = np.loadtxt('camera_matrix.txt')
dist = np.loadtxt('dist_coeffs.txt')

print()
print("─" * 50)
print("Calibration data saved:")
print(f"  {K_path}")
print(f"  {dist_path}")
print()
print("To load in your project:")
print("  K    = np.load('camera_matrix.npy')")
print("  dist = np.load('dist_coeffs.npy')")
print("═" * 50)