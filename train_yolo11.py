# train_yolo11.py
from ultralytics import YOLO

# Load pretrained YOLOv11 model
model = YOLO('yolo11n.pt')  # or yolo11s.pt, yolo11m.pt

# Train the model
results = model.train(
    data='yolo_dataset_split/data.yaml',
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
print(f"Best weights: {model.trainer.best}")
