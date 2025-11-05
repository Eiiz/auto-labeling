# train_yolo11.py
from ultralytics import YOLO

if __name__ == '__main__':
    # Load pretrained YOLOv11 model
    model = YOLO('yolo11n-seg.pt')  # Segmentation model
    
    # Train the model
    results = model.train(
        data='yolo_dataset_split/data.yaml',
        epochs=50,
        imgsz=640,
        batch=8,  # Giảm batch size để tránh OOM trên GTX 1650
        name='object_detector_seg',
        patience=50,
        save=True,
        device=0,  # GPU 0
        workers=0  # FIX: Set workers=0 để tránh multiprocessing issue trên Windows
    )
    
    # Validate
    results = model.val()
    
    print("Training completed!")
    print(f"Best weights: {model.trainer.best}")
