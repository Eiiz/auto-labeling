import cv2
import mediapipe as mp
import os
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor
from ultralytics import YOLO

# Khởi tạo YOLO
print("Đang load YOLOv8-hand model...")
yolo_hand_model = YOLO("models/hand_yolov8n.pt")
print("YOLOv8-hand model loaded!")

# Khởi tạo MediaPipe hands
print("Đang load MediaPipe Hands...")
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Khởi tạo SAM model
print("Đang load SAM model...")
sam_checkpoint = "models/sam_vit_b_01ec64.pth"
model_type = "vit_b"
device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)
print(f"SAM model loaded on {device}")

# Đếm số lần capture
capture_count = 0

# Mở camera
cap = cv2.VideoCapture(0)

print("\n" + "="*60)
print("FINAL PIPELINE: YOLO + SAM + Object Detection")
print("="*60)
print("Nhấn 's' để capture và xử lý, 'q' để thoát")
print("Nhấn 'r' để show result window\n")

result_window_open = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Không thể đọc camera")
        break
    
    # Chuyển đổi BGR sang RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Hiển thị preview
    cv2.imshow('Final Pipeline - Press S to capture', frame)
    
    # Xử lý phím nhấn
    key = cv2.waitKey(1) & 0xFF
    
    # Nhấn 's' để capture và xử lý
    if key == ord('s'):
        capture_count += 1
        
        # Tạo folder mới
        process_folder = f"final_results/process_{capture_count}"
        os.makedirs(process_folder, exist_ok=True)
        
        h, w, c = frame.shape
        
        print(f"\n{'='*60}")
        print(f"PROCESS {capture_count}")
        print(f"{'='*60}")
        
        # Set image cho SAM
        predictor.set_image(rgb_frame)
        
        # ============================================================
        # STEP 1: YOLO detect hand bbox
        # ============================================================
        print("Step 1 - YOLO detecting hand...")
        
        yolo_results = yolo_hand_model(frame, verbose=False)
        hand_boxes = []
        
        for result in yolo_results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                hand_boxes.append((x1, y1, x2, y2, conf))
        
        if not hand_boxes:
            print("❌ Không detect được hand! Thử lại.")
            continue
        
        x1, y1, x2, y2, conf = hand_boxes[0]
        print(f"✓ YOLO bbox: ({x1},{y1},{x2},{y2}), conf={conf:.3f}")
        
        # ============================================================
        # STEP 2: MediaPipe detect 21 landmarks
        # ============================================================
        print("Step 2 - MediaPipe detecting landmarks...")
        
        mp_results = hands.process(rgb_frame)
        
        if not mp_results.multi_hand_landmarks:
            print("❌ Không detect được landmarks! Thử lại.")
            continue
        
        hand_landmarks = mp_results.multi_hand_landmarks[0]
        landmark_points = []
        for landmark in hand_landmarks.landmark:
            lx = int(landmark.x * w)
            ly = int(landmark.y * h)
            landmark_points.append([lx, ly])
        
        print(f"✓ MediaPipe: {len(landmark_points)} landmarks")
        
        # Lưu ảnh với YOLO + landmarks
        step2_frame = frame.copy()
        cv2.rectangle(step2_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        mp_drawing.draw_landmarks(step2_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.imwrite(f"{process_folder}/1_yolo_landmarks.jpg", step2_frame)
        
        # ============================================================
        # STEP 3: SAM segment với YOLO Box + 21 Points
        # ============================================================
        print("Step 3 - SAM segmenting (YOLO Box + 21 Points)...")
        
        input_points = np.array(landmark_points)
        input_labels = np.ones(len(landmark_points))
        input_box = np.array([x1, y1, x2, y2])
        
        masks, scores, _ = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            box=input_box,
            multimask_output=True
        )
        
        best_idx = np.argmax(scores)
        sam_mask = masks[best_idx]
        sam_score = scores[best_idx]
        
        print(f"✓ SAM score: {sam_score:.4f}")
        
        # Lưu SAM result
        step3_frame = np.zeros_like(frame)
        step3_frame[sam_mask] = frame[sam_mask]
        cv2.rectangle(step3_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for lx, ly in landmark_points:
            cv2.circle(step3_frame, (lx, ly), 3, (0, 255, 255), -1)
        cv2.imwrite(f"{process_folder}/2_sam_segment.jpg", step3_frame)
        
        # ============================================================
        # STEP 4: Skin detection - Remove hand, keep object
        # ============================================================
        print("Step 4 - Skin detection to remove hand...")
        
        # Tạo skin mask
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask_full = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Làm sạch skin mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask_full = cv2.morphologyEx(skin_mask_full, cv2.MORPH_CLOSE, kernel)
        skin_mask_full = cv2.morphologyEx(skin_mask_full, cv2.MORPH_OPEN, kernel)
        
        # SAM mask binary
        sam_mask_binary = (sam_mask * 255).astype(np.uint8)
        
        # Hand mask = SAM ∩ Skin
        hand_mask = cv2.bitwise_and(sam_mask_binary, skin_mask_full)
        
        # Object mask = SAM - Hand
        object_mask = cv2.bitwise_and(sam_mask_binary, cv2.bitwise_not(hand_mask))
        
        # Làm sạch object mask
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        print(f"✓ Hand and object separated")
        
        # Visualize separation
        step4_frame = np.zeros_like(frame)
        
        # Hand (xanh lá)
        hand_colored = frame.copy()
        hand_colored[:, :, 1] = np.clip(hand_colored[:, :, 1] * 1.3, 0, 255).astype(np.uint8)
        step4_frame = np.where(hand_mask[:, :, None] > 0, hand_colored, step4_frame)
        
        # Object (đỏ)
        object_colored = frame.copy()
        object_colored[:, :, 2] = np.clip(object_colored[:, :, 2] * 1.3, 0, 255).astype(np.uint8)
        step4_frame = np.where(object_mask[:, :, None] > 0, object_colored, step4_frame)
        
        cv2.imwrite(f"{process_folder}/3_hand_object_separation.jpg", step4_frame)
        
        # ============================================================
        # STEP 5: Object detection - Annotate with bbox
        # ============================================================
        print("Step 5 - Detecting and annotating objects...")
        
        # Tìm contours của object
        object_contours, _ = cv2.findContours(object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Result frame: Ảnh gốc + annotations
        result_frame = frame.copy()
        
        object_count = 0
        detected_objects = []
        
        for contour in object_contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Filter noise
                object_count += 1
                
                # Tính bounding box
                obj_x, obj_y, obj_w, obj_h = cv2.boundingRect(contour)
                
                # Vẽ bbox màu đỏ dày
                cv2.rectangle(result_frame, (obj_x, obj_y), 
                             (obj_x + obj_w, obj_y + obj_h), (0, 0, 255), 3)
                
                # Vẽ contour màu tím
                cv2.drawContours(result_frame, [contour], -1, (255, 0, 255), 2)
                
                # Label với background
                label = f"Object {object_count}"
                label_detail = f"{obj_w}x{obj_h}px, area={area:.0f}"
                
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                
                # Background cho label
                cv2.rectangle(result_frame, 
                             (obj_x, obj_y - 50), 
                             (obj_x + max(label_w, 150) + 10, obj_y), 
                             (0, 0, 255), -1)
                
                # Text
                cv2.putText(result_frame, label, (obj_x + 5, obj_y - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(result_frame, label_detail, (obj_x + 5, obj_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                detected_objects.append({
                    'id': object_count,
                    'bbox': (obj_x, obj_y, obj_w, obj_h),
                    'area': area,
                    'center': (obj_x + obj_w//2, obj_y + obj_h//2)
                })
                
                print(f"  ✓ Object {object_count}: bbox=({obj_x},{obj_y},{obj_w},{obj_h}), area={area:.0f}px")
        
        # Vẽ hand contour (xanh lá) để reference
        hand_contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result_frame, hand_contours, -1, (0, 255, 0), 2)
        
        # Summary text trên góc trái
        summary_bg = result_frame.copy()
        cv2.rectangle(summary_bg, (0, 0), (300, 80), (0, 0, 0), -1)
        result_frame = cv2.addWeighted(result_frame, 0.7, summary_bg, 0.3, 0)
        
        cv2.putText(result_frame, f"Objects Detected: {object_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(result_frame, f"SAM Score: {sam_score:.3f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Lưu result
        result_file = f"{process_folder}/4_RESULT.jpg"
        cv2.imwrite(result_file, result_frame)
        print(f"✓ Result saved: {result_file}")
        
        # ============================================================
        # Summary
        # ============================================================
        print(f"\n{'='*60}")
        print(f"✅ COMPLETED PROCESS {capture_count}")
        print(f"{'='*60}")
        print(f"📁 Results: {process_folder}/")
        print(f"  1. YOLO + Landmarks")
        print(f"  2. SAM Segment (score={sam_score:.4f})")
        print(f"  3. Hand/Object Separation")
        print(f"  4. RESULT - {object_count} object(s) detected")
        print(f"{'='*60}\n")
        
        # Show result window
        cv2.imshow('RESULT - Press any key to close', result_frame)
        result_window_open = True
    
    # Nhấn 'r' để show lại result
    if key == ord('r') and capture_count > 0:
        latest_result = f"final_results/process_{capture_count}/4_RESULT.jpg"
        if os.path.exists(latest_result):
            result_img = cv2.imread(latest_result)
            cv2.imshow('RESULT - Press any key to close', result_img)
            result_window_open = True
    
    # Nhấn 'q' để thoát
    if key == ord('q'):
        break

# Giải phóng resources
cap.release()
cv2.destroyAllWindows()
hands.close()

print("\n✅ Pipeline completed. Goodbye!")

