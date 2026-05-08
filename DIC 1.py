import cv2
import numpy as np
import pandas as pd

# ---- Load images ----
img1 = cv2.imread("a.jpg", 0)
img2 = cv2.imread("b.jpg", 0)

if img1 is None or img2 is None:
    print("Error: Image not loaded.")
    exit()

# ---- Ensure same size ----
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# ---- GRID points (DIC-style) ----
h, w = img1.shape
step = 20

grid_y, grid_x = np.mgrid[step:h:step, step:w:step]
points = np.vstack((grid_x.ravel(), grid_y.ravel())).T.astype(np.float32)
p0 = points.reshape(-1, 1, 2)

# ---- Optical flow ----
lk_params = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
)

p1, st, err = cv2.calcOpticalFlowPyrLK(img1, img2, p0, None, **lk_params)

if p1 is None:
    print("Tracking failed.")
    exit()

# ---- Valid points ----
good_old = p0[st == 1]
good_new = p1[st == 1]

# ---- Displacement (pixels) ----
displacements = good_new - good_old

# =========================================================
# 🔥 CALIBRATION (CHANGE THIS VALUE BASED ON YOUR SETUP)
# =========================================================
scale = 0.0002   # meters per pixel (example)

# ---- Convert to meters ----
u_pixels = displacements[:, 0]
v_pixels = displacements[:, 1]

u_meters = u_pixels * scale
v_meters = v_pixels * scale

# ---- Original coordinates (optional convert to meters too) ----
x_pixels = good_old[:, 0]
y_pixels = good_old[:, 1]

x_meters = x_pixels * scale
y_meters = y_pixels * scale

# ---- Create DataFrame ----
df = pd.DataFrame({
    "x (m)": x_meters,
    "y (m)": y_meters,
    "u (m)": u_meters,
    "v (m)": v_meters
})

# ---- Save to Excel ----
df.to_excel("dic_displacement_meters.xlsx", index=False)

print("✅ Displacement (in meters) saved to dic_displacement_meters.xlsx")