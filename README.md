# 🤖 Auto-Labeling Pipeline

Automatic object detection and YOLO dataset generation using YOLO + MediaPipe + SAM.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download models to models/
#    - hand_yolov8n.pt
#    - sam_vit_b_01ec64.pth

# 3. Run pipeline
python auto_labeling_pipeline.py
```

## 📁 Project Structure

```
Auto-labeling/
│
├── 🌟 Main Scripts
│   └── auto_labeling_pipeline.py    # Complete pipeline (START HERE!)
│
├── 📦 Modules
│   └── modules/
│       ├── record_webcam.py         # Step 1: Record video
│       ├── extract_frames.py        # Step 2: Extract frames
│       ├── process_extracted_frames.py  # Step 3: Process AI
│       ├── export_yolo_annotations.py   # Step 4: Export
│       ├── prepare_yolo_dataset.py      # Step 5: Split
│       ├── train_yolo11.py              # Step 6: Train
│       └── quick_visualize.py           # Utility
│
├── 🎥 Inference
│   └── inference/
│       ├── inference_webcam.py      # Real-time detection
│       └── inference_simple.py      # Simple version
│
├── 🔬 Prototypes (Reference)
│   └── prototypes/
│       ├── success_sam_inhand.py
│       └── sucess_pipeline.py
│
├── 📚 Documentation
│   └── docs/
│       ├── README.md                # Full documentation
│       ├── QUICKSTART.md            # Quick guide
│       ├── README_YOLO_DATASET.md
│       ├── PROJECT_STRUCTURE.md
│       └── CLEANUP_SUMMARY.md
│
├── 🤖 Models
│   └── models/
│       ├── hand_yolov8n.pt
│       └── sam_vit_b_01ec64.pth
│
├── 📹 Data & Output
│   ├── recordings/                  # Videos & frames
│   ├── final_results/               # Processed results
│   ├── yolo_dataset/                # Annotations
│   ├── yolo_dataset_split/          # Train/val split
│   └── runs/segment/                # Training output
│
└── requirements.txt

```

## 🎯 Usage

### End User (Recommended)

```bash
python auto_labeling_pipeline.py
```

### Developer (Individual steps)

```bash
python modules/record_webcam.py
python modules/extract_frames.py --video recordings/webcam_xxx.avi
# ... etc
```

### Inference

```bash
python inference/inference_webcam.py --model runs/segment/xxx/weights/best.pt
```

## 📖 Full Documentation

See `docs/README.md` for complete documentation.

See `docs/QUICKSTART.md` for 5-minute setup guide.

## 🎓 How It Works

1. **Record** - Capture video of hand holding object
2. **Extract** - Smart frame extraction (similarity filtering)
3. **Process** - YOLO (hand) + MediaPipe (landmarks) + SAM (segmentation)
4. **Hybrid Detection** - Hole detection + Region growing (NEW! 🎯)
5. **Export** - Generate YOLO polygon annotations
6. **Split** - 80/20 train/val split
7. **Train** - YOLOv11 segmentation model
8. **Inference** - Real-time detection

### ✨ NEW: Hybrid Approach (Step 8)

Kết hợp 2 phương pháp:
- **Hole Detection**: Tìm object trong holes của hand mask
- **Region Growing**: Lan tỏa từ holes theo color similarity (LAB color space)

→ Kết quả: Phát hiện object hoàn chỉnh hơn, kể cả khi nhô ra ngoài tay!

📖 Chi tiết: [HYBRID_APPROACH_README.md](HYBRID_APPROACH_README.md)

## 🛠️ Requirements

* Python 3.9+
* CUDA GPU (recommended)
* Webcam

See `requirements.txt` for package dependencies.

## 📝 License

MIT

---

**Made with ❤️ using YOLO, MediaPipe, and SAM**

