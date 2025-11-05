"""
Quick Test Script for Hybrid Approach
======================================
Test hybrid region growing trên một frame đơn lẻ

Usage:
    python test_hybrid_approach.py --image path/to/image.jpg
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import numpy as np
import argparse
from pathlib import Path

# Import modules
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.process_extracted_frames import region_growing_from_holes


def simple_test_region_growing(image_path: str):
    """
    Simple test của region growing function
    
    Test steps:
    1. Load image
    2. Tạo dummy holes (click points)
    3. Run region growing
    4. Visualize
    """
    print(f"Loading image: {image_path}")
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"❌ Cannot load image: {image_path}")
        return
    
    h, w = img.shape[:2]
    print(f"Image size: {w}x{h}")
    
    # Interactive: click để chọn seed points
    print("\n📍 Click on object để chọn seed points")
    print("   - Left click: add seed point")
    print("   - Right click: remove last seed point")
    print("   - Press 'q': quit và chạy region growing")
    print("   - Press 'r': reset\n")
    
    seed_points = []
    img_display = img.copy()
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal seed_points, img_display
        
        if event == cv2.EVENT_LBUTTONDOWN:
            seed_points.append((x, y))
            img_display = img.copy()
            for px, py in seed_points:
                cv2.circle(img_display, (px, py), 5, (0, 255, 0), -1)
                cv2.circle(img_display, (px, py), 10, (0, 255, 0), 2)
            cv2.imshow("Select Seeds", img_display)
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            if seed_points:
                seed_points.pop()
                img_display = img.copy()
                for px, py in seed_points:
                    cv2.circle(img_display, (px, py), 5, (0, 255, 0), -1)
                    cv2.circle(img_display, (px, py), 10, (0, 255, 0), 2)
                cv2.imshow("Select Seeds", img_display)
    
    cv2.namedWindow("Select Seeds")
    cv2.setMouseCallback("Select Seeds", mouse_callback)
    cv2.imshow("Select Seeds", img_display)
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            seed_points = []
            img_display = img.copy()
            cv2.imshow("Select Seeds", img_display)
    
    cv2.destroyAllWindows()
    
    if len(seed_points) == 0:
        print("❌ No seed points selected")
        return
    
    print(f"\n✅ Selected {len(seed_points)} seed points")
    print(f"Seed points: {seed_points}")
    
    # Tạo dummy hole contours từ seed points
    hole_contours = []
    for (x, y) in seed_points:
        # Tạo circle nhỏ quanh seed point
        radius = 10
        circle_contour = []
        for angle in range(0, 360, 30):
            rad = np.deg2rad(angle)
            px = int(x + radius * np.cos(rad))
            py = int(y + radius * np.sin(rad))
            circle_contour.append([[px, py]])
        hole_contours.append(np.array(circle_contour))
    
    # Tạo dummy hand contour (toàn bộ image)
    hand_contour = np.array([
        [[0, 0]], 
        [[w-1, 0]], 
        [[w-1, h-1]], 
        [[0, h-1]]
    ])
    
    # Test với các threshold khác nhau
    thresholds = [
        (10, 15, 15),  # Chặt
        (15, 20, 20),  # Default
        (20, 25, 25),  # Lỏng
    ]
    
    results = []
    
    for threshold in thresholds:
        print(f"\nTesting with LAB threshold: {threshold}")
        
        mask = region_growing_from_holes(
            img,
            hole_contours,
            hand_contour,
            lab_threshold=threshold,
            spatial_limit=False,  # No spatial limit for this test
            expansion_margin=0
        )
        
        # Count pixels
        pixel_count = np.sum(mask > 0)
        print(f"  Pixels detected: {pixel_count} ({pixel_count/(h*w)*100:.2f}%)")
        
        # Visualize
        result_img = img.copy()
        result_overlay = img.copy()
        result_overlay[:, :, 2] = np.clip(result_overlay[:, :, 2] * 1.5, 0, 255).astype(np.uint8)
        result_img = np.where(mask[:, :, None] > 0, result_overlay, result_img)
        
        # Draw contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result_img, contours, -1, (0, 255, 255), 2)
        
        # Draw seed points
        for px, py in seed_points:
            cv2.circle(result_img, (px, py), 5, (0, 255, 0), -1)
        
        # Add text
        text = f"LAB: {threshold} | Pixels: {pixel_count}"
        cv2.putText(result_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        results.append((threshold, result_img, pixel_count))
    
    # Display results side by side
    print("\n📊 Results:")
    print("="*60)
    for threshold, _, pixel_count in results:
        print(f"LAB {threshold}: {pixel_count} pixels")
    
    # Stack images horizontally
    combined = np.hstack([r[1] for r in results])
    
    # Resize if too large
    display_width = 1800
    if combined.shape[1] > display_width:
        scale = display_width / combined.shape[1]
        new_width = display_width
        new_height = int(combined.shape[0] * scale)
        combined = cv2.resize(combined, (new_width, new_height))
    
    cv2.imshow("Region Growing Results (Left: Tight, Middle: Default, Right: Loose)", combined)
    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save results
    output_dir = "test_results"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "hybrid_test_results.jpg")
    cv2.imwrite(output_path, combined)
    print(f"\n✅ Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Test hybrid region growing approach")
    parser.add_argument("--image", type=str, required=True, help="Path to test image")
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"❌ Image not found: {args.image}")
        return
    
    simple_test_region_growing(args.image)


if __name__ == "__main__":
    main()

