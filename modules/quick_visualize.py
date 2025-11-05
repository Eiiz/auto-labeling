"""
Quick visualization script - visualizes ALL images in dataset
Supports multi-class visualization with different colors per class
"""

import os
import sys
import glob
import yaml

try:
    import cv2
    import numpy as np
except ImportError:
    print("Error: opencv-python not installed")
    print("Install with: pip install opencv-python")
    sys.exit(1)

# Add parent directory to path to import class_manager
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.class_manager import ClassManager


def parse_label(label_path, img_w, img_h):
    """Parse YOLO segmentation label"""
    annotations = []
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            
            class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            
            # Convert to pixels
            points = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * img_w)
                y = int(coords[i + 1] * img_h)
                points.append([x, y])
            
            annotations.append((class_id, np.array(points, dtype=np.int32)))
    
    return annotations


def get_class_colors(num_classes):
    """Generate distinct colors for each class"""
    # Predefined colors for common classes
    colors = [
        (0, 0, 255),      # 0: Red
        (0, 255, 0),      # 1: Green
        (255, 0, 0),      # 2: Blue
        (0, 255, 255),    # 3: Yellow
        (255, 0, 255),    # 4: Magenta
        (255, 255, 0),    # 5: Cyan
        (128, 0, 128),    # 6: Purple
        (255, 165, 0),    # 7: Orange
        (255, 192, 203),  # 8: Pink
        (0, 128, 128),    # 9: Teal
    ]
    
    # Add more colors if needed
    while len(colors) < num_classes:
        # Generate random distinct colors
        hue = int(180 * len(colors) / num_classes)
        color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(map(int, color)))
    
    return colors


def visualize(img_path, label_path, output_path, class_manager):
    """Visualize annotation on image with multi-class support"""
    img = cv2.imread(img_path)
    if img is None:
        print(f"Cannot read: {img_path}")
        return False
    
    h, w = img.shape[:2]
    overlay = img.copy()
    
    if not os.path.exists(label_path):
        print(f"No label: {label_path}")
        cv2.imwrite(output_path, img)
        return False
    
    annotations = parse_label(label_path, w, h)
    
    # Count objects per class
    class_counts = {}
    classes = class_manager.list_classes()
    num_classes = max(classes.keys()) + 1 if classes else 1
    colors = get_class_colors(num_classes)
    
    for class_id, polygon in annotations:
        if len(polygon) < 3:
            continue
        
        # Get class name
        class_name = class_manager.get_class_name(class_id)
        
        # Get color for this class
        color = colors[class_id % len(colors)]
        
        # Count objects
        if class_id not in class_counts:
            class_counts[class_id] = 0
        class_counts[class_id] += 1
        
        # Create label
        obj_num = class_counts[class_id]
        label = f"{class_name} {obj_num}"
        
        # Fill polygon
        cv2.fillPoly(overlay, [polygon], color)
        
        # Draw contour (thicker for visibility)
        cv2.polylines(img, [polygon], True, color, 3)
        
        # Add label at centroid
        M = cv2.moments(polygon)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Text with background
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (cx - text_w//2 - 5, cy - text_h - 5), 
                         (cx + text_w//2 + 5, cy + baseline + 5), color, -1)
            cv2.putText(img, label, (cx - text_w//2, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Blend overlay
    result = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    
    # Add summary text
    if class_counts:
        summary_parts = []
        for class_id in sorted(class_counts.keys()):
            class_name = class_manager.get_class_name(class_id)
            count = class_counts[class_id]
            summary_parts.append(f"{class_name}: {count}")
        summary = " | ".join(summary_parts)
    else:
        summary = "No objects detected"
    
    # Draw summary with outline for visibility
    cv2.putText(result, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(result, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    cv2.imwrite(output_path, result)
    return True


def main():
    dataset_dir = "yolo_dataset"
    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")
    output_dir = "visualize_output"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load class manager
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    class_manager = ClassManager(yaml_path)
    
    # Get all images
    image_files = glob.glob(os.path.join(images_dir, "*.jpg"))
    image_files.extend(glob.glob(os.path.join(images_dir, "*.png")))
    image_files.extend(glob.glob(os.path.join(images_dir, "*.jpeg")))
    image_files.sort()
    
    if not image_files:
        print(f"❌ No images found in {images_dir}")
        return
    
    print("=" * 60)
    print(f"📊 Visualizing ALL images in dataset")
    print("=" * 60)
    print(f"Found {len(image_files)} images")
    
    if class_manager.nc > 0:
        print(f"Classes: {class_manager.nc}")
        for cid, cname in sorted(class_manager.list_classes().items()):
            print(f"  {cid}: {cname}")
    print("=" * 60)
    print()
    
    success_count = 0
    skipped_count = 0
    
    for img_path in image_files:
        # Get base name (without extension)
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, f"{base_name}.txt")
        output_path = os.path.join(output_dir, f"{base_name}_visualized.jpg")
        
        if not os.path.exists(img_path):
            print(f"✗ Image not found: {img_path}")
            skipped_count += 1
            continue
        
        if visualize(img_path, label_path, output_path, class_manager):
            success_count += 1
            if success_count % 10 == 0:
                print(f"  Progress: {success_count}/{len(image_files)} images...")
        else:
            skipped_count += 1
    
    print()
    print("=" * 60)
    print(f"✅ Visualization complete!")
    print(f"   Success: {success_count} images")
    print(f"   Skipped: {skipped_count} images")
    print(f"   Output: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()

