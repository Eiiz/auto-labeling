import cv2
import numpy as np

# Load Step 4 image
img4 = cv2.imread(r"final_results\batch_20251105_154012\frame_000_4.jpg")

# Convert to binary mask
gray = cv2.cvtColor(img4, cv2.COLOR_BGR2GRAY)
_, sam_mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

# Find contours with RETR_CCOMP
contours, hierarchy = cv2.findContours(sam_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

print(f"Total contours: {len(contours)}")
print(f"Hierarchy shape: {hierarchy.shape if hierarchy is not None else None}")

if hierarchy is not None:
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        parent = hierarchy[0][i][3]
        print(f"Contour {i}: area={area:.0f}, parent={parent}")
        
        if parent >= 0:
            print(f"  → This is a HOLE!")

# Visualize
viz = img4.copy()
for i, contour in enumerate(contours):
    if hierarchy is not None and hierarchy[0][i][3] >= 0:
        # Draw holes in red
        cv2.drawContours(viz, [contour], -1, (0, 0, 255), 3)
    else:
        # Draw external in green
        cv2.drawContours(viz, [contour], -1, (0, 255, 0), 2)

cv2.imwrite("debug_holes_viz.jpg", viz)
print("\nVisualization saved to: debug_holes_viz.jpg")

