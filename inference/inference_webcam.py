"""
Real-time object detection using trained YOLO segmentation model
- Opens webcam
- Detects and segments objects in hand
- Displays results with masks and bounding boxes
"""

import os
# Fix OpenMP duplicate library error
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import numpy as np
from ultralytics import YOLO
import argparse


def draw_results(frame, results):
    """
    Draw segmentation masks and bounding boxes on frame
    
    Args:
        frame: Input frame
        results: YOLO results
        
    Returns:
        Annotated frame
    """
    annotated = frame.copy()
    
    if results and len(results) > 0:
        result = results[0]
        
        # Check if there are any detections
        if result.boxes is not None and len(result.boxes) > 0:
            # Get masks if available
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                
                # Draw each mask
                for i, mask in enumerate(masks):
                    # Resize mask to frame size
                    mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                    mask_bool = mask_resized > 0.5
                    
                    # Create colored overlay
                    color = (0, 0, 255)  # Red for objects
                    overlay = annotated.copy()
                    overlay[mask_bool] = overlay[mask_bool] * 0.5 + np.array(color) * 0.5
                    annotated = overlay.astype(np.uint8)
                    
                    # Draw contour
                    contours, _ = cv2.findContours(
                        (mask_resized > 0.5).astype(np.uint8), 
                        cv2.RETR_EXTERNAL, 
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(annotated, contours, -1, color, 2)
            
            # Draw bounding boxes
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Draw bbox
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                
                # Draw label
                label = f"Object {conf:.2f}"
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (int(x1), int(y1) - label_h - 10), 
                             (int(x1) + label_w, int(y1)), (0, 255, 0), -1)
                cv2.putText(annotated, label, (int(x1), int(y1) - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    return annotated


def find_webcam():
    """Try to find working webcam by testing indices 0-5"""
    for i in [1, 0, 2, 3, 4, 5]:  # Prioritize index 1 (external webcam)
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cap.release()
                return i
            cap.release()
    return None


def main():
    parser = argparse.ArgumentParser(description="Real-time object detection with trained YOLO model")
    parser.add_argument("--model", type=str, default="runs/segment/object_detector_seg/weights/best.pt", 
                       help="Path to trained model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: auto-detect)")
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model: {args.model}")
    try:
        model = YOLO(args.model)
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nMake sure you have trained the model first:")
        print("  python train_yolo11.py")
        return
    
    # Find webcam
    if args.camera is not None:
        camera_index = args.camera
    else:
        camera_index = find_webcam()
        if camera_index is None:
            print("✗ No webcam found!")
            return
    
    print(f"✓ Using camera index: {camera_index}")
    
    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"✗ Cannot open camera {camera_index}")
        return
    
    # Set camera properties (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n" + "="*60)
    print("Real-time Object Detection")
    print("="*60)
    print("Controls:")
    print("  's' - Save current frame")
    print("  'q' - Quit")
    print("="*60 + "\n")
    
    frame_count = 0
    save_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("✗ Cannot read frame from camera")
            break
        
        # Run inference
        results = model.predict(
            frame, 
            conf=args.conf, 
            iou=args.iou,
            verbose=False,
            device=0  # Use GPU if available
        )
        
        # Draw results
        annotated_frame = draw_results(frame, results)
        
        # Add FPS counter
        frame_count += 1
        
        # Add info text
        info_text = f"FPS: {cap.get(cv2.CAP_PROP_FPS):.1f} | Conf: {args.conf} | Press 's' to save, 'q' to quit"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Display
        cv2.imshow('Object Detection - Trained Model', annotated_frame)
        
        # Key handling
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            # Save frame
            save_count += 1
            filename = f"inference_result_{save_count:04d}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"✓ Saved: {filename}")
        
        elif key == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Inference completed!")


if __name__ == "__main__":
    main()

