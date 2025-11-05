"""
Script to prepare YOLO dataset for training
- Split images into train/val sets
- Update data.yaml
"""

import os
import sys
import shutil
import random
import yaml
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.class_manager import ClassManager

def split_dataset(source_images, source_labels, output_dir, train_ratio=0.9):
    """
    Split dataset into train/val sets
    
    Args:
        source_images: Path to images folder
        source_labels: Path to labels folder
        output_dir: Output directory for organized dataset
        train_ratio: Ratio of training data (default 0.8 = 80% train, 20% val)
    """
    
    # Tạo cấu trúc thư mục
    train_images = f"{output_dir}/images/train"
    val_images = f"{output_dir}/images/val"
    train_labels = f"{output_dir}/labels/train"
    val_labels = f"{output_dir}/labels/val"
    
    for folder in [train_images, val_images, train_labels, val_labels]:
        os.makedirs(folder, exist_ok=True)
    
    # Lấy danh sách tất cả images
    image_files = [f for f in os.listdir(source_images) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print("❌ No images found!")
        return
    
    # Shuffle và split
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)
    
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    print(f"\n{'='*60}")
    print(f"Splitting dataset...")
    print(f"{'='*60}")
    print(f"Total images: {len(image_files)}")
    print(f"Train: {len(train_files)} ({train_ratio*100:.0f}%)")
    print(f"Val: {len(val_files)} ({(1-train_ratio)*100:.0f}%)")
    print(f"{'='*60}\n")
    
    # Copy train files
    print("Copying train files...")
    for img_file in train_files:
        # Copy image
        src_img = f"{source_images}/{img_file}"
        dst_img = f"{train_images}/{img_file}"
        shutil.copy2(src_img, dst_img)
        
        # Copy label
        label_file = img_file.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
        src_label = f"{source_labels}/{label_file}"
        dst_label = f"{train_labels}/{label_file}"
        
        if os.path.exists(src_label):
            shutil.copy2(src_label, dst_label)
    
    # Copy val files
    print("Copying val files...")
    for img_file in val_files:
        # Copy image
        src_img = f"{source_images}/{img_file}"
        dst_img = f"{val_images}/{img_file}"
        shutil.copy2(src_img, dst_img)
        
        # Copy label
        label_file = img_file.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
        src_label = f"{source_labels}/{label_file}"
        dst_label = f"{val_labels}/{label_file}"
        
        if os.path.exists(src_label):
            shutil.copy2(src_label, dst_label)
    
    print(f"✅ Dataset split complete!")
    print(f"Output: {output_dir}/\n")
    
    # Load classes from source data.yaml or create new
    source_yaml = os.path.join(os.path.dirname(source_images), "..", "yolo_dataset", "data.yaml")
    if not os.path.exists(source_yaml):
        source_yaml = os.path.join(os.path.dirname(source_images), "data.yaml")
    
    # Load class manager
    if os.path.exists(source_yaml):
        class_manager = ClassManager(source_yaml)
        print(f"✅ Loaded {class_manager.nc} classes from {source_yaml}")
    else:
        # Fallback: create default
        print("⚠️  No source data.yaml found, using default classes")
        class_manager = ClassManager()
        class_manager.get_class_id("object")
    
    # Create updated data.yaml with all classes
    class_manager.update_yaml(output_dir)
    yaml_path = f"{output_dir}/data.yaml"
    
    print(f"✅ Created data.yaml: {yaml_path}")
    print(f"\n{'='*60}")
    print(f"Dataset ready for training!")
    print(f"Classes: {class_manager.nc}")
    for cid, cname in sorted(class_manager.list_classes().items()):
        print(f"  {cid}: {cname}")
    print(f"{'='*60}\n")
    
    return yaml_path


def print_training_instructions(yaml_path):
    """Print instructions for training YOLOv11"""
    
    print("\n" + "="*60)
    print("📚 HOW TO TRAIN YOLOv11")
    print("="*60)
    
    print("\n1️⃣ Install Ultralytics:")
    print("   pip install ultralytics")
    
    print("\n2️⃣ Train YOLOv11:")
    print("   from ultralytics import YOLO")
    print("")
    print("   # Load pretrained model")
    print("   model = YOLO('yolo11n.pt')")
    print("")
    print(f"   # Train")
    print(f"   results = model.train(")
    print(f"       data='{yaml_path}',")
    print(f"       epochs=100,")
    print(f"       imgsz=640,")
    print(f"       batch=16,")
    print(f"       name='hand_object_detector'")
    print(f"   )")
    
    print("\n3️⃣ Or use CLI:")
    print(f"   yolo task=detect mode=train model=yolo11n.pt data={yaml_path} epochs=100 imgsz=640")
    
    print("\n4️⃣ Validate:")
    print("   results = model.val()")
    
    print("\n5️⃣ Inference:")
    print("   results = model.predict('image.jpg')")
    
    print("\n" + "="*60)
    print("📊 Tips:")
    print("="*60)
    print("- Use yolo11n.pt for fast training (nano model)")
    print("- Use yolo11s.pt or yolo11m.pt for better accuracy")
    print("- Increase epochs if needed (100-300)")
    print("- Adjust batch size based on GPU memory")
    print("- Check results in runs/detect/hand_object_detector/")
    print("="*60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split YOLO dataset into train/val sets")
    parser.add_argument("--train-ratio", type=float, default=0.9, 
                       help="Train ratio (0-1), default: 0.9 (90%% train, 10%% val)")
    args = parser.parse_args()
    
    # Configuration
    source_images = "yolo_dataset/images"
    source_labels = "yolo_dataset/labels"
    output_dir = "yolo_dataset_split"
    
    # Check if source exists
    if not os.path.exists(source_images):
        print(f"❌ Source images not found: {source_images}")
        print("Please run pipeline_final.py first to generate dataset!")
        exit(1)
    
    # Split dataset
    yaml_path = split_dataset(source_images, source_labels, output_dir, train_ratio=args.train_ratio)
    
    # Print training instructions
    if yaml_path:
        print_training_instructions(yaml_path)
        
        # Create training script example
        train_script = f"""# train_yolo11.py
from ultralytics import YOLO

# Load pretrained YOLOv11 model
model = YOLO('yolo11n.pt')  # or yolo11s.pt, yolo11m.pt

# Train the model
results = model.train(
    data='{yaml_path}',
    epochs=100,
    imgsz=640,
    batch=16,
    name='hand_object_detector',
    patience=50,
    save=True,
    device=0  # GPU 0, or 'cpu' for CPU training
)

# Validate
results = model.val()

print("Training completed!")
print(f"Best weights: {{model.trainer.best}}")
"""
        
        with open("train_yolo11.py", 'w') as f:
            f.write(train_script)
        
        print("✅ Created training script: train_yolo11.py")
        print("   Run: python train_yolo11.py")

