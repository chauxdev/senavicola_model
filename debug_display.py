import cv2
import numpy as np

frame = cv2.imread('captura_1778720554.png')
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

h, w = frame.shape[:2]
frame_area = h * w
best_cnt = None
best_score = 0

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 0.01 * frame_area or area > 0.9 * frame_area:
        continue
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    x, y, bw, bh = cv2.boundingRect(cnt)
    if bh == 0: continue
    aspect = bw / bh
    if not (1.5 <= aspect <= 10.0): continue
    
    score = area * (1.0 if len(approx) == 4 else 0.7)
    if score > best_score:
        best_score = score
        best_cnt = cnt

if best_cnt is not None:
    print("Canny Found display contour!")
    x, y, bw, bh = cv2.boundingRect(best_cnt)
    print(f"Rect: {x}, {y}, {bw}, {bh}")
else:
    print("Canny No display contour found.")
