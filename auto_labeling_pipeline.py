"""
COMPLETE AUTO-LABELING PIPELINE
================================
Full end-to-end pipeline for creating custom object detection dataset:
1. Record video from webcam
2. Extract frames with similarity filtering
3. Process frames (YOLO + MediaPipe + SAM)
4. Export YOLO annotations
5. Split dataset train/val
6. Train YOLO model
7. Real-time inference

Usage:
    python auto_labeling_pipeline.py
"""

import os
import sys
import cv2
import glob
import shutil
import random
import subprocess
from datetime import datetime
from pathlib import Path

# Add modules to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.class_manager import ClassManager


class Colors:
    """ANSI color codes"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    """Print formatted header"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*70}")
    print(f"{text:^70}")
    print(f"{'='*70}{Colors.ENDC}\n")


def print_step(step_num, text):
    """Print step header"""
    print(f"\n{Colors.BOLD}{Colors.GREEN}[STEP {step_num}] {text}{Colors.ENDC}")
    print(f"{Colors.YELLOW}{'-'*70}{Colors.ENDC}")


def print_info(text):
    """Print info message"""
    print(f"{Colors.CYAN}ℹ {text}{Colors.ENDC}")


def print_success(text):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.ENDC}")


def print_error(text):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.ENDC}")


def get_user_input(prompt, default=None):
    """Get user input with optional default"""
    if default:
        user_input = input(f"{Colors.BOLD}{prompt} [{default}]: {Colors.ENDC}").strip()
        return user_input if user_input else default
    else:
        return input(f"{Colors.BOLD}{prompt}: {Colors.ENDC}").strip()


def confirm_action(prompt):
    """Ask for user confirmation"""
    response = input(f"{Colors.YELLOW}{prompt} (y/n): {Colors.ENDC}").strip().lower()
    return response == 'y'


def run_command(command_args, description):
    """Run a subprocess with safe argument passing (handles Windows paths with spaces)."""
    print_info(f"Running: {description}")
    try:
        subprocess.run(command_args, check=True)
        print_success(f"Completed: {description}")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed: {description}")
        print_error(f"Error: {e}")
        return False


def step_1_record_video():
    """Step 1: Record video from webcam"""
    print_step(1, "RECORD VIDEO FROM WEBCAM")
    
    if not confirm_action("Do you want to record a new video?"):
        video_path = get_user_input("Enter path to existing video", "recordings/webcam_latest.avi")
        if os.path.exists(video_path):
            print_success(f"Using existing video: {video_path}")
            return video_path
        else:
            print_error("Video not found!")
            return None
    
    # Ask for camera selection
    print_info("Camera selection:")
    camera_choice = get_user_input("Auto-detect camera or specify index? (auto/index)", "auto")
    camera_index = None
    
    if camera_choice.lower() != "auto" and camera_choice.lower() != "a":
        try:
            camera_index = int(camera_choice)
            print_success(f"Using camera index: {camera_index}")
        except ValueError:
            print_error("Invalid camera index, using auto-detect")
            camera_index = None
    
    print_info("Recording video...")
    print_info("Press 'o' to start/stop recording, 'q' to quit")
    
    cmd = [sys.executable, "modules/record_webcam.py"]
    if camera_index is not None:
        cmd.extend(["--camera", str(camera_index)])
    
    if run_command(cmd, "Video recording"):
        # Find latest video
        videos = glob.glob("recordings/webcam_*.avi")
        if videos:
            latest_video = max(videos, key=os.path.getmtime)
            print_success(f"Video saved: {latest_video}")
            return latest_video
    
    return None


def step_2_extract_frames(video_path):
    """Step 2: Extract frames from video"""
    print_step(2, "EXTRACT FRAMES FROM VIDEO")
    
    # Default values - optimized for hand-held video with moving hands
    default_every = 1
    default_min_interval = 0.0
    default_blur_thresh = 100.0  # Default enabled to filter blur
    default_similarity_thresh = 0.85  # Filter similar frames (0-1, higher=stricter)
    
    # Display default configuration
    print_info("Default configuration (optimized for hand videos):")
    print(f"  Every: {default_every} frame(s)")
    print(f"  Min interval: {default_min_interval}s")
    print(f"  Blur threshold: {default_blur_thresh} (filters blurry frames)")
    print(f"  Similarity threshold: {default_similarity_thresh} (filters duplicate frames)")
    
    # Ask if user wants to change config
    change_config = confirm_action("Do you want to change frame extraction settings?")
    
    if change_config:
        every = int(get_user_input("Save every N frames", str(default_every)))
        min_interval = float(get_user_input("Min interval between frames (seconds)", str(default_min_interval)))
        blur_thresh = float(get_user_input("Blur filter threshold (higher=stricter, 0=disable)", str(default_blur_thresh)))
        similarity_thresh = float(get_user_input("Similarity threshold (0-1, higher=more filtering)", str(default_similarity_thresh)))
    else:
        # Use default values
        every = default_every
        min_interval = default_min_interval
        blur_thresh = default_blur_thresh
        similarity_thresh = default_similarity_thresh
        print_success("Using default configuration")
    
    cmd = [
        sys.executable,
        "modules/extract_frames.py",
        "--video", str(video_path),
        "--every", str(every),
        "--min-interval", str(min_interval),
        "--blur-thresh", str(blur_thresh),
        "--similarity-thresh", str(similarity_thresh),
    ]
    
    if run_command(cmd, "Frame extraction"):
        # Find latest frames directory
        frames_dirs = glob.glob("recordings/frames_*")
        if frames_dirs:
            latest_frames_dir = max(frames_dirs, key=os.path.getmtime)
            num_frames = len(glob.glob(os.path.join(latest_frames_dir, "*.jpg")))
            print_success(f"Extracted {num_frames} frames to: {latest_frames_dir}")
            return latest_frames_dir
    
    return None


def step_3_process_frames(frames_dir):
    """Step 3: Process frames with YOLO + MediaPipe + SAM"""
    print_step(3, "PROCESS FRAMES (YOLO + MediaPipe + SAM)")
    
    print_info("This may take a while depending on number of frames...")
    
    cmd = [
        sys.executable,
        "modules/process_extracted_frames.py",
        "--input-dir", str(frames_dir),
    ]
    
    if run_command(cmd, "Frame processing"):
        # Find latest batch directory
        batch_dirs = glob.glob("final_results/batch_*")
        if batch_dirs:
            latest_batch_dir = max(batch_dirs, key=os.path.getmtime)
            num_processed = len(glob.glob(os.path.join(latest_batch_dir, "*_7.jpg")))
            print_success(f"Processed {num_processed} frames to: {latest_batch_dir}")
            # Optional: immediate visualize of processed results
            try:
                if confirm_action("Visualize processed images?"):
                    run_command([sys.executable, "modules/visualize_batch_results.py", "--batch-dir", str(latest_batch_dir)], "Preview processed batch")
            except Exception:
                pass
            return latest_batch_dir
    
    return None


def get_class_configuration():
    """Get class configuration from user - support multi-class"""
    print_header("CLASS CONFIGURATION")
    
    # Load existing classes
    yaml_path = "yolo_dataset/data.yaml"
    class_manager = ClassManager(yaml_path)
    
    existing_classes = class_manager.list_classes()
    
    if existing_classes:
        print_info(f"Existing classes found: {len(existing_classes)}")
        for class_id, name in sorted(existing_classes.items()):
            print(f"  {class_id}: {name}")
        print()
        
        choice = get_user_input("Add new class or use existing? (new/existing)", "new")
        
        if choice.lower() == "existing":
            # List available classes
            print("\nAvailable classes:")
            for class_id, name in sorted(existing_classes.items()):
                print(f"  [{class_id}] {name}")
            
            class_input = get_user_input("Enter class ID or name")
            
            # Try to parse as ID first
            try:
                class_id = int(class_input)
                if class_id in existing_classes:
                    class_name = existing_classes[class_id]
                else:
                    print_error(f"Class ID {class_id} not found, using name instead")
                    class_name = class_input
            except ValueError:
                # Not a number, treat as name
                class_name = class_input
                # Find ID if exists
                for cid, cname in existing_classes.items():
                    if cname.lower() == class_input.lower():
                        class_id = cid
                        break
                else:
                    # Not found, will create new
                    class_name = class_input
        else:
            # New class
            class_name = get_user_input("Enter class name for your object", "object")
            class_id = class_manager.get_class_id(class_name)
    else:
        # No existing classes
        print_info("No existing classes found. Creating new dataset.")
        class_name = get_user_input("Enter class name for your object", "object")
        class_id = class_manager.get_class_id(class_name)
    
    print_success(f"Selected class: {class_id} = {class_name}")
    print_success(f"Total classes: {class_manager.nc}")
    
    return class_name, class_manager


def step_4_export_annotations(batch_dir, class_name, append_mode=False):
    """Step 4: Export YOLO annotations"""
    print_step(4, "EXPORT YOLO ANNOTATIONS")
    
    if not append_mode:
        # Ask about existing dataset
        if os.path.exists("yolo_dataset"):
            print_info("Existing dataset found!")
            choice = get_user_input("Delete existing dataset or append? (delete/append)", "append")
            
            if choice.lower() == "delete":
                if confirm_action("⚠️  Are you sure you want to DELETE existing dataset?"):
                    shutil.rmtree("yolo_dataset")
                    print_info("Removed old dataset")
                    append_mode = False
                else:
                    print_info("Keeping existing dataset, will append")
                    append_mode = True
            else:
                append_mode = True
        else:
            append_mode = False
    
    cmd = [
        sys.executable,
        "modules/export_yolo_annotations.py",
        "--batch-dir", str(batch_dir),
        "--class-name", str(class_name),
    ]
    
    if run_command(cmd, "Annotation export"):
        num_images = len(glob.glob("yolo_dataset/images/*.jpg"))
        print_success(f"Exported annotations. Total images: {num_images}")
        return True
    
    return False


def step_5_split_dataset():
    """Step 5: Split dataset into train/val"""
    print_step(5, "SPLIT DATASET (TRAIN/VAL)")
    
    train_ratio = float(get_user_input("Train ratio (0-1)", "0.9"))
    
    # Clean previous split if exists
    if os.path.exists("yolo_dataset_split"):
        shutil.rmtree("yolo_dataset_split")
    
    cmd = [
        sys.executable,
        "modules/prepare_yolo_dataset.py",
        "--train-ratio", str(train_ratio),
    ]
    
    if run_command(cmd, "Dataset split"):
        train_images = len(glob.glob("yolo_dataset_split/images/train/*.jpg"))
        val_images = len(glob.glob("yolo_dataset_split/images/val/*.jpg"))
        print_success(f"Split complete: {train_images} train, {val_images} val")
        return True
    
    return False


def step_6_train_model(class_name):
    """Step 6: Train YOLO model"""
    print_step(6, "TRAIN YOLO SEGMENTATION MODEL")
    
    # Default training configuration
    default_epochs = 10
    default_batch_size = 16
    default_imgsz = 640
    
    # Display default configuration
    print_info("Default training configuration:")
    print(f"  Epochs: {default_epochs}")
    print(f"  Batch size: {default_batch_size}")
    print(f"  Image size: {default_imgsz}")
    print()
    
    # Ask if user wants to change config
    change_config = confirm_action("Do you want to change training configuration?")
    
    if change_config:
        epochs = int(get_user_input("Number of epochs", str(default_epochs)))
        batch_size = int(get_user_input("Batch size", str(default_batch_size)))
        imgsz = int(get_user_input("Image size", str(default_imgsz)))
    else:
        # Use default values
        epochs = default_epochs
        batch_size = default_batch_size
        imgsz = default_imgsz
        print_success("Using default configuration")
    
    model_name = f"{class_name.lower()}_detector"
    
    # Create custom training script
    train_script = f"""
import os
# Fix OpenMP duplicate library error on Windows/Conda
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from ultralytics import YOLO
import torch

if __name__ == '__main__':
    model = YOLO('yolo11n-seg.pt')

    # Auto-select device: use CUDA:0 if available, else CPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    env_device = os.environ.get('ULTRALYTICS_DEVICE')
    if env_device is not None:
        device = env_device

    results = model.train(
        data='yolo_dataset_split/data.yaml',
        epochs={epochs},
        imgsz={imgsz},
        batch={batch_size},
        name='{model_name}',
        patience=50,
        save=True,
        device=device,
        workers=0
    )

    results = model.val()
    print("Training completed!")
"""
    
    with open("_train_temp.py", 'w') as f:
        f.write(train_script)
    
    print_info(f"Training model: {model_name}")
    print_info("This will take a while...")
    
    if run_command([sys.executable, "_train_temp.py"], "Model training"):
        os.remove("_train_temp.py")
        model_path = f"runs/segment/{model_name}/weights/best.pt"
        print_success(f"Model trained: {model_path}")
        return model_path
    
    return None


def step_7_inference(model_path, class_name):
    """Step 7: Real-time inference"""
    print_step(7, "REAL-TIME INFERENCE")
    
    if not confirm_action("Run real-time inference with webcam?"):
        print_info("Skipping inference")
        return
    
    # Ask for camera selection
    print_info("Camera selection:")
    camera_choice = get_user_input("Auto-detect camera or specify index? (auto/index)", "auto")
    camera_index = None
    
    if camera_choice.lower() != "auto" and camera_choice.lower() != "a":
        try:
            camera_index = int(camera_choice)
            print_success(f"Using camera index: {camera_index}")
        except ValueError:
            print_error("Invalid camera index, using auto-detect")
            camera_index = None
    
    print_info("Starting inference...")
    print_info("Press 's' to save frame, 'q' to quit")
    
    cmd = [
        sys.executable,
        "inference/inference_webcam.py",
        "--model", str(model_path),
    ]
    if camera_index is not None:
        cmd.extend(["--camera", str(camera_index)])
    
    run_command(cmd, "Real-time inference")


def main():
    """Main pipeline"""
    print_header("AUTO-LABELING PIPELINE FOR CUSTOM OBJECT DETECTION")
    
    print(f"{Colors.BOLD}This script will guide you through:{Colors.ENDC}")
    print("  1. Record video from webcam")
    print("  2. Extract frames with similarity filtering")
    print("  3. Process frames (YOLO + MediaPipe + SAM)")
    print("  4. Export YOLO annotations")
    print("  5. Split dataset (train/val)")
    print("  6. Train YOLO segmentation model")
    print("  7. Real-time inference")
    
    if not confirm_action("\nReady to start?"):
        print_info("Aborted by user")
        return
    
    # Get class configuration (multi-class support)
    class_name, class_manager = get_class_configuration()
    
    # Step 1: Record video
    video_path = step_1_record_video()
    if not video_path:
        print_error("Failed to get video")
        return
    
    # Step 2: Extract frames
    frames_dir = step_2_extract_frames(video_path)
    if not frames_dir:
        print_error("Failed to extract frames")
        return
    
    # Step 3: Process frames
    batch_dir = step_3_process_frames(frames_dir)
    if not batch_dir:
        print_error("Failed to process frames")
        return
    
    # Step 4: Export annotations (with append mode support)
    append_mode = os.path.exists("yolo_dataset")
    if not step_4_export_annotations(batch_dir, class_name, append_mode):
        print_error("Failed to export annotations")
        return
    
    # Step 5: Split dataset
    if not step_5_split_dataset():
        print_error("Failed to split dataset")
        return
    
    # Step 6: Train model
    model_path = step_6_train_model(class_name)
    if not model_path:
        print_error("Failed to train model")
        return
    
    # Step 7: Inference
    step_7_inference(model_path, class_name)
    
    # Summary
    print_header("PIPELINE COMPLETED")
    print_success(f"Class processed: {class_name}")
    
    # Show all classes
    final_manager = ClassManager("yolo_dataset/data.yaml")
    all_classes = final_manager.list_classes()
    if len(all_classes) > 1:
        print_success(f"All classes in dataset: {len(all_classes)}")
        for cid, cname in sorted(all_classes.items()):
            print(f"  {cid}: {cname}")
    
    print_success(f"Model saved: {model_path}")
    print_success(f"Dataset: yolo_dataset_split/")
    
    print(f"\n{Colors.BOLD}Next steps:{Colors.ENDC}")
    print(f"  • Run inference: python inference/inference_webcam.py --model {model_path}")
    print(f"  • View results: runs/segment/{class_name.lower()}_detector/")
    print(f"  • Add more objects: Run pipeline again with different class name")
    print(f"  • Collect more data for existing classes and retrain to improve accuracy")
    
    print_header("THANK YOU!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Pipeline interrupted by user{Colors.ENDC}")
        sys.exit(0)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

