"""
Simple real-time inference with trained model
Uses YOLO's built-in visualization
"""

import os
import glob
import argparse
# Fix OpenMP duplicate library error
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
from ultralytics import YOLO


def find_latest_model(base_dir="runs/segment"):
    """Find the latest trained model in runs/segment/*/weights/best.pt"""
    if not os.path.isdir(base_dir):
        return None
    
    pattern = os.path.join(base_dir, "*/weights/best.pt")
    models = glob.glob(pattern)
    
    if not models:
        return None
    
    # Sort by modification time, latest first
    models.sort(key=os.path.getmtime, reverse=True)
    return models[0]


def main():
    parser = argparse.ArgumentParser(description="Simple real-time inference with trained YOLO model")
    parser.add_argument("--model", type=str, default=None, 
                       help="Path to model weights (default: auto-detect latest)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--camera", type=int, default=None, 
                       help="Camera index (default: auto-detect, USB webcam prioritized)")
    args = parser.parse_args()
    
    # Find model path
    if args.model:
        model_path = args.model
    else:
        print("Searching for latest trained model...")
        model_path = find_latest_model()
        if model_path is None:
            print("✗ No trained model found!")
            print("\nAvailable options:")
            print("  1. Train a model first:")
            print("     python auto_labeling_pipeline.py")
            print("     or")
            print("     python modules/train_yolo11.py")
            print("  2. Specify model path:")
            print("     python inference/inference_simple.py --model <path_to_model>")
            return
        print(f"✓ Found model: {model_path}")
    
    # Load model
    print(f"\nLoading model: {model_path}")
    try:
        if not os.path.exists(model_path):
            print(f"✗ Model not found: {model_path}")
            return
        model = YOLO(model_path)
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Find webcam
    if args.camera is not None:
        # Use specified camera index
        camera_index = args.camera
        print(f"Using specified camera index: {camera_index}")
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"✗ Cannot open camera {camera_index}")
            return
        # Test if camera works
        ret, _ = cap.read()
        if not ret:
            print(f"✗ Camera {camera_index} cannot read frames")
            cap.release()
            return
        print(f"✓ Camera {camera_index} working!")
    else:
        # Auto-detect: Try external USB webcam first (index 1), then built-in (0), then others
        print("Searching for available cameras...")
        available_cameras = []
        
        # Test cameras from index 0-10
        for cam_idx in range(10):
            test_cap = cv2.VideoCapture(cam_idx)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                if ret:
                    available_cameras.append(cam_idx)
                    print(f"  ✓ Found camera at index {cam_idx}")
                test_cap.release()
        
        if not available_cameras:
            print("✗ No camera found!")
            print("\nTips:")
            print("  - Make sure your USB webcam is connected")
            print("  - Try specifying camera index manually:")
            print("    python inference/inference_simple.py --camera 0")
            print("    python inference/inference_simple.py --camera 1")
            return
        
        # Prioritize: external USB (1) > built-in (0) > others
        if 1 in available_cameras:
            camera_index = 1
        elif 0 in available_cameras:
            camera_index = 0
        else:
            camera_index = available_cameras[0]
        
        print(f"\n✓ Using camera index: {camera_index}")
        if len(available_cameras) > 1:
            print(f"  (Found {len(available_cameras)} cameras: {available_cameras})")
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"✗ Cannot open camera {camera_index}")
            return
    
    print("\nPress 'q' to quit\n")
    
    # Real-time inference
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Predict with YOLO (built-in visualization)
        results = model.predict(
            frame,
            conf=args.conf,
            show=False,
            verbose=False
        )
        
        # Get annotated frame
        annotated = results[0].plot()
        
        # Show
        cv2.imshow('Object Detection', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

