"""
Class Manager for Multi-Object Pipeline
========================================
Manages class names and IDs for multi-class object detection.
Supports appending new classes and merging datasets.
"""

import os
import yaml
from pathlib import Path


class ClassManager:
    """Manages class names and IDs for YOLO dataset"""
    
    def __init__(self, yaml_path: str = "yolo_dataset/data.yaml"):
        self.yaml_path = yaml_path
        self.classes = {}
        self.nc = 0
        
        if os.path.exists(yaml_path):
            self.load_from_yaml(yaml_path)
        else:
            # Initialize empty
            self.classes = {}
            self.nc = 0
    
    def load_from_yaml(self, yaml_path: str):
        """Load classes from existing data.yaml"""
        try:
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f)
            
            if data and 'names' in data:
                # Convert names dict to class_id -> class_name mapping
                for class_id_str, class_name in data['names'].items():
                    class_id = int(class_id_str)
                    self.classes[class_id] = class_name
                
                self.nc = len(self.classes)
                print(f"✅ Loaded {self.nc} classes from {yaml_path}")
        except Exception as e:
            print(f"⚠️  Could not load from {yaml_path}: {e}")
            self.classes = {}
            self.nc = 0
    
    def get_class_id(self, class_name: str) -> int:
        """Get class ID for a class name, create new if doesn't exist"""
        # Check if class already exists
        for class_id, name in self.classes.items():
            if name.lower() == class_name.lower():
                return class_id
        
        # Create new class
        new_id = self.nc
        self.classes[new_id] = class_name
        self.nc += 1
        print(f"📝 Added new class: {new_id} = {class_name}")
        return new_id
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from class ID"""
        return self.classes.get(class_id, f"unknown_{class_id}")
    
    def list_classes(self) -> dict:
        """List all classes"""
        return self.classes.copy()
    
    def update_yaml(self, output_dir: str = None):
        """Update data.yaml with current classes"""
        if output_dir is None:
            output_dir = os.path.dirname(self.yaml_path)
        
        yaml_path = os.path.join(output_dir, "data.yaml")
        os.makedirs(output_dir, exist_ok=True)
        
        # Build names dict
        names_dict = {}
        for class_id in sorted(self.classes.keys()):
            names_dict[class_id] = self.classes[class_id]
        
        yaml_content = f"""# YOLOv11 Dataset Configuration
path: {os.path.abspath(output_dir)}
train: images
val: images

# Classes
names:
"""
        for class_id in sorted(names_dict.keys()):
            yaml_content += f"  {class_id}: {names_dict[class_id]}\n"
        
        yaml_content += f"""
# Number of classes
nc: {self.nc}
"""
        
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"✅ Updated {yaml_path} with {self.nc} classes:")
        for class_id, name in sorted(self.classes.items()):
            print(f"   {class_id}: {name}")
        
        return yaml_path


def get_or_create_class_manager(yaml_path: str = "yolo_dataset/data.yaml") -> ClassManager:
    """Get existing ClassManager or create new one"""
    return ClassManager(yaml_path)

