"""
Script to export detected objects from batch processing to YOLO segmentation format
- Reads processed frames from final_results/batch_*
- Extracts ONLY object contours (polygons) from Step 7
- Saves to yolo_dataset/ in YOLO segmentation format (polygon vertices)
- Supports multi-class and append mode

YOLO Segmentation Format:
class_id x1 y1 x2 y2 x3 y3 ... (normalized polygon vertices)

Supports multiple classes and appending to existing dataset.
"""

import argparse
import os
import sys
import glob
import cv2
import numpy as np
from pathlib import Path
import shutil

# Add parent directory to path to import class_manager
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.class_manager import ClassManager


def find_latest_batch_dir(base_dir: str = "final_results") -> str | None:
    if not os.path.isdir(base_dir):
        return None
    candidates = []
    for name in os.listdir(base_dir):
        if name.startswith("batch_") and os.path.isdir(os.path.join(base_dir, name)):
            full = os.path.join(base_dir, name)
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                continue
            candidates.append((mtime, full))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def extract_object_contours_from_step7(step7_img_path: str) -> list:
    """
    Phân tích ảnh Step 7 để extract OBJECT contours (viền tím - magenta)
    
    Step 7 có:
    - Hand contour: viền xanh lá (không cần)
    - Object contours: viền TÍM (255, 0, 255) - CẦN LABEL
    
    Returns:
        list of object contours
    """
    step7_img = cv2.imread(step7_img_path)
    
    if step7_img is None:
        return []
    
    h, w = step7_img.shape[:2]
    
    # Tìm viền TÍM (magenta) - object contours
    # Magenta: B=255, G=0, R=255
    hsv = cv2.cvtColor(step7_img, cv2.COLOR_BGR2HSV)
    
    # Mask cho màu tím/magenta
    # HSV: Hue ~280-320 (tím), Saturation high, Value high
    lower_magenta1 = np.array([140, 50, 50])
    upper_magenta1 = np.array([170, 255, 255])
    magenta_mask = cv2.inRange(hsv, lower_magenta1, upper_magenta1)
    
    # Clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    magenta_mask = cv2.morphologyEx(magenta_mask, cv2.MORPH_CLOSE, kernel)
    magenta_mask = cv2.morphologyEx(magenta_mask, cv2.MORPH_DILATE, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(magenta_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area
    object_contours = [c for c in contours if cv2.contourArea(c) > 300]
    
    return object_contours


def extract_object_contours_from_step8_hybrid(step8_img_path: str) -> list:
    """
    Phân tích ảnh Step 8 (HYBRID) để extract OBJECT contours
    
    Step 8 có:
    - Hand contour: viền xanh lá (không cần)
    - Object contours: viền VÀNG/CYAN (255, 255, 0) - CẦN LABEL
    - Overlay màu vàng cho objects
    
    Returns:
        list of object contours
    """
    step8_img = cv2.imread(step8_img_path)
    
    if step8_img is None:
        return []
    
    h, w = step8_img.shape[:2]
    
    # Tìm viền VÀNG (yellow/cyan) - object contours
    # Yellow: B=0, G=255, R=255
    hsv = cv2.cvtColor(step8_img, cv2.COLOR_BGR2HSV)
    
    # Mask cho màu vàng
    # HSV: Hue ~20-30 (vàng), Saturation high, Value high
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([40, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_DILATE, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area
    object_contours = [c for c in contours if cv2.contourArea(c) > 300]
    
    return object_contours


def contour_to_yolo_polygon(contour: np.ndarray, img_width: int, img_height: int, simplify: bool = True) -> list:
    """
    Convert OpenCV contour to YOLO polygon format (normalized vertices)
    
    Args:
        contour: OpenCV contour (N, 1, 2) shape
        img_width: Image width
        img_height: Image height
        simplify: Simplify polygon to reduce points
        
    Returns:
        List of normalized [x1, y1, x2, y2, ...] coordinates
    """
    # Simplify contour if needed
    if simplify:
        epsilon = 0.005 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)
    
    # Flatten and normalize
    points = contour.reshape(-1, 2)
    normalized = []
    
    for point in points:
        x_norm = point[0] / img_width
        y_norm = point[1] / img_height
        # Clamp to [0, 1]
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        normalized.extend([x_norm, y_norm])
    
    return normalized


def format_yolo_segmentation_line(class_id: int, polygon: list) -> str:
    """
    Format YOLO segmentation line: class_id x1 y1 x2 y2 x3 y3 ...
    
    Args:
        class_id: Class ID (0=object)
        polygon: List of normalized [x1, y1, x2, y2, ...] coordinates
        
    Returns:
        Formatted string for .txt file
    """
    coords_str = ' '.join([f"{coord:.6f}" for coord in polygon])
    return f"{class_id} {coords_str}"


def export_annotations(batch_dir: str, output_images_dir: str, output_labels_dir: str, 
                       class_id: int, class_name: str, start_idx: int = 1, use_step8: bool = True):
    """
    Export ONLY OBJECT annotations from batch processing results to YOLO segmentation format
    
    Args:
        batch_dir: Path to batch_* directory
        output_images_dir: Output directory for images
        output_labels_dir: Output directory for labels
        class_id: Class ID to assign to objects
        class_name: Class name (for naming files)
        start_idx: Starting index for naming (default 1)
        use_step8: Use Step 8 (hybrid) instead of Step 7 (default True)
    """
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)
    
    # Tìm tất cả _1.jpg files (ảnh gốc)
    original_images = sorted(glob.glob(os.path.join(batch_dir, "*_1.jpg")))
    
    if not original_images:
        print(f"Không tìm thấy ảnh gốc trong: {batch_dir}")
        return 0
    
    print(f"Tìm thấy {len(original_images)} ảnh để export")
    
    exported_count = 0
    skipped_count = 0
    
    for img_path in original_images:
        base_name = os.path.basename(img_path).replace("_1.jpg", "")
        
        # Tìm Step 8 (hybrid) hoặc Step 7 (fallback)
        if use_step8:
            step_path = img_path.replace("_1.jpg", "_8.jpg")
            step_name = "step8"
        else:
            step_path = img_path.replace("_1.jpg", "_7.jpg")
            step_name = "step7"
        
        if not os.path.exists(step_path):
            print(f"Bỏ qua {base_name}: thiếu {step_name}")
            skipped_count += 1
            continue
        
        # Đọc ảnh gốc để lấy kích thước
        img = cv2.imread(img_path)
        if img is None:
            print(f"Bỏ qua {base_name}: không đọc được ảnh")
            skipped_count += 1
            continue
        
        h, w = img.shape[:2]
        
        # Extract OBJECT contours từ Step 8 (hybrid) hoặc Step 7
        if use_step8:
            object_contours = extract_object_contours_from_step8_hybrid(step_path)
        else:
            object_contours = extract_object_contours_from_step7(step_path)
        
        # Nếu không có object thì skip
        if len(object_contours) == 0:
            print(f"Bỏ qua {base_name}: không detect được object")
            skipped_count += 1
            continue
        
        # Tạo label file
        annotations = []
        
        # Add ONLY object annotations (class 0)
        for obj_contour in object_contours:
            area = cv2.contourArea(obj_contour)
            if area < 300:  # Filter nhiễu nhỏ
                continue
            
            obj_polygon = contour_to_yolo_polygon(obj_contour, w, h, simplify=True)
            if len(obj_polygon) < 6:  # Cần ít nhất 3 điểm
                continue
            
            # Use provided class_id
            annotations.append(format_yolo_segmentation_line(class_id, obj_polygon))
        
        # Nếu không có annotation nào (sau filter) thì skip
        if len(annotations) == 0:
            print(f"Bỏ qua {base_name}: không có object hợp lệ sau filter")
            skipped_count += 1
            continue
        
        # Save files với naming convention: {class_name}_XXXX
        output_name = f"{class_name.lower()}_{start_idx + exported_count:04d}"
        
        # Copy image
        output_img_path = os.path.join(output_images_dir, f"{output_name}.jpg")
        shutil.copy2(img_path, output_img_path)
        
        # Save label
        output_label_path = os.path.join(output_labels_dir, f"{output_name}.txt")
        with open(output_label_path, 'w') as f:
            f.write('\n'.join(annotations))
        
        exported_count += 1
        
        if exported_count % 10 == 0:
            print(f"Đã export {exported_count} samples...")
    
    print(f"\n{'='*60}")
    print(f"✅ Export hoàn tất!")
    print(f"{'='*60}")
    print(f"Exported: {exported_count} samples")
    print(f"Skipped: {skipped_count} samples")
    print(f"Images: {output_images_dir}")
    print(f"Labels: {output_labels_dir}")
    print(f"Format: YOLO segmentation (polygon)")
    print(f"Class: {class_id} = {class_name}")
    print(f"{'='*60}\n")
    
    return exported_count


def update_data_yaml(output_dir: str, class_manager: ClassManager):
    """Update data.yaml with all classes from ClassManager"""
    class_manager.update_yaml(output_dir)


def main():
    parser = argparse.ArgumentParser(description="Export batch processing results to YOLO format")
    parser.add_argument("--batch-dir", type=str, default=None, help="Path to batch_* directory (default: latest in final_results/)")
    parser.add_argument("--output", type=str, default="yolo_dataset", help="Output directory (default: yolo_dataset/)")
    parser.add_argument("--class-name", type=str, default="object", help="Class name for this batch (default: object)")
    parser.add_argument("--start-idx", type=int, default=None, help="Starting index for naming (default: auto-detect)")
    parser.add_argument("--use-step8", action="store_true", default=True, help="Use Step 8 (hybrid) instead of Step 7 (default: True)")
    parser.add_argument("--use-step7", dest="use_step8", action="store_false", help="Use Step 7 instead of Step 8")
    args = parser.parse_args()
    
    batch_dir = args.batch_dir
    if batch_dir is None:
        batch_dir = find_latest_batch_dir("final_results")
        if batch_dir is None:
            print("❌ Không tìm thấy batch directory trong final_results/")
            print("Hãy chạy process_extracted_frames.py trước!")
            return
        print(f"Tự động chọn batch mới nhất: {batch_dir}\n")
    
    if not os.path.isdir(batch_dir):
        print(f"❌ Không tồn tại directory: {batch_dir}")
        return
    
    output_dir = args.output
    output_images_dir = os.path.join(output_dir, "images")
    output_labels_dir = os.path.join(output_dir, "labels")
    
    # Load or create class manager
    yaml_path = os.path.join(output_dir, "data.yaml")
    class_manager = ClassManager(yaml_path)
    
    # Get or create class ID for this class name
    class_name = args.class_name
    class_id = class_manager.get_class_id(class_name)
    
    print(f"\n{'='*60}")
    print(f"📊 Class Information:")
    print(f"   Class ID: {class_id}")
    print(f"   Class Name: {class_name}")
    print(f"   Total Classes: {class_manager.nc}")
    print(f"{'='*60}\n")
    
    # Determine starting index
    if args.start_idx is not None:
        start_idx = args.start_idx
    else:
        # Auto-detect from existing files of this class
        pattern = f"{class_name.lower()}_*.jpg"
        existing_images = glob.glob(os.path.join(output_images_dir, pattern))
        if existing_images:
            # Extract max index
            indices = []
            for img_path in existing_images:
                basename = os.path.basename(img_path)
                try:
                    # Extract number from pattern: classname_XXXX.jpg
                    parts = basename.replace(".jpg", "").split("_")
                    if len(parts) >= 2:
                        idx = int(parts[-1])
                        indices.append(idx)
                except ValueError:
                    continue
            if indices:
                start_idx = max(indices) + 1
                print(f"📁 Dataset đã tồn tại cho class '{class_name}'. Tiếp tục từ index {start_idx}\n")
            else:
                start_idx = 1
        else:
            start_idx = 1
    
    # Print which step is being used
    step_name = "Step 8 (HYBRID: Region Growing)" if args.use_step8 else "Step 7 (Hole Detection)"
    print(f"📌 Using: {step_name}\n")
    
    # Export annotations
    count = export_annotations(batch_dir, output_images_dir, output_labels_dir, 
                               class_id, class_name, start_idx, use_step8=args.use_step8)
    
    if count > 0:
        # Update data.yaml with all classes
        update_data_yaml(output_dir, class_manager)
        
        # Print next steps
        print("📚 BƯỚC TIẾP THEO:")
        print("="*60)
        print(f"1. Collect thêm data nếu cần (recommend >= 100 samples)")
        print(f"   Hiện tại: {len(glob.glob(os.path.join(output_images_dir, '*.jpg')))} samples")
        print(f"")
        print(f"2. Split dataset cho training:")
        print(f"   python prepare_yolo_dataset.py")
        print(f"")
        print(f"3. Train YOLOv11:")
        print(f"   python train_yolo11.py")
        print("="*60)


if __name__ == "__main__":
    main()

