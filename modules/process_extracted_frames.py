import argparse
import os
import glob
from datetime import datetime
# Fix OpenMP duplicate library error
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import mediapipe as mp

# Try to import segment_anything, if not available show installation guide
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("\n" + "="*70)
    print("⚠️  MODULE 'segment_anything' NOT FOUND!")
    print("="*70)
    print("\n📦 To install Segment Anything Model (SAM), run:")
    print("   pip install git+https://github.com/facebookresearch/segment-anything.git")
    print("\n   Or:")
    print("   pip install segment-anything")
    print("\n📥 You also need to download SAM model checkpoint:")
    print("   https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")
    print("   (Save to: auto-labeling/models/sam_vit_b_01ec64.pth)")
    print("="*70)
    print("\n❌ Cannot continue without SAM. Exiting...")
    exit(1)


def find_latest_frames_dir(base_dir: str = "recordings") -> str | None:
    if not os.path.isdir(base_dir):
        return None
    candidates = []
    for name in os.listdir(base_dir):
        if name.startswith("frames_") and os.path.isdir(os.path.join(base_dir, name)):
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


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def process_image(frame: np.ndarray,
                  yolo_hand_model: YOLO,
                  hands_detector,
                  predictor: SamPredictor) -> dict:
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Step 2: YOLO detect + landmarks
    processed_frame = frame.copy()
    yolo_results = yolo_hand_model(frame, verbose=False)
    hand_boxes = []
    for result in yolo_results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            conf = float(box.conf[0])
            hand_boxes.append((x1, y1, x2, y2))
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(processed_frame, f"Hand {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # MediaPipe landmarks
    results = hands_detector.process(rgb_frame)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                processed_frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Step 3: keep YOLO bbox regions
    step3_frame = np.zeros_like(frame)
    for (x1, y1, x2, y2) in hand_boxes:
        pad = 50
        x1_p = max(0, x1 - pad)
        x2_p = min(w, x2 + pad)
        y1_p = max(0, y1 - pad)
        y2_p = min(h, y2 + pad)
        step3_frame[y1_p:y2_p, x1_p:x2_p] = frame[y1_p:y2_p, x1_p:x2_p]

    # Step 4: SAM segment hand-only
    predictor.set_image(rgb_frame)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    skin_mask_full = cv2.inRange(ycrcb, lower_skin, upper_skin)

    step4_frame = np.zeros_like(frame)

    if hand_boxes and results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            points = []
            for landmark in hand_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                if 0 <= x < w and 0 <= y < h:
                    if skin_mask_full[y, x] > 0:
                        points.append([x, y])
            if len(points) >= 5:
                input_points = np.array(points)
                input_labels = np.ones(len(points))
                masks, scores, logits = predictor.predict(
                    point_coords=input_points,
                    point_labels=input_labels,
                    multimask_output=False
                )
                mask = masks[0]
                mask_3 = np.stack([mask] * 3, axis=-1)
                temp = np.where(mask_3, frame, 0)
                step4_frame = cv2.bitwise_or(step4_frame, temp.astype(np.uint8))

    # Step 5: split hand vs object
    # APPROACH MỚI: Dùng convex hull của landmarks để định nghĩa hand region chính xác
    gray_step4 = cv2.cvtColor(step4_frame, cv2.COLOR_BGR2GRAY)
    _, sam_mask = cv2.threshold(gray_step4, 1, 255, cv2.THRESH_BINARY)
    
    # Tạo hand mask từ convex hull của landmarks (vùng tay chắc chắn)
    hand_mask_from_landmarks = np.zeros((h, w), dtype=np.uint8)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Lấy tất cả landmarks
            landmark_points = []
            for landmark in hand_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                if 0 <= x < w and 0 <= y < h:
                    landmark_points.append([x, y])
            
            if len(landmark_points) >= 3:
                # Tạo convex hull từ landmarks
                landmark_points = np.array(landmark_points)
                hull = cv2.convexHull(landmark_points)
                cv2.fillConvexPoly(hand_mask_from_landmarks, hull, 255)
    
    # Hand segment = SAM mask ∩ convex hull (vùng tay được landmarks xác nhận)
    hand_segment_mask = cv2.bitwise_and(sam_mask, hand_mask_from_landmarks)
    
    # Làm sạch hand mask nhẹ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hand_segment_mask = cv2.morphologyEx(hand_segment_mask, cv2.MORPH_CLOSE, kernel)
    hand_segment_mask = cv2.morphologyEx(hand_segment_mask, cv2.MORPH_OPEN, kernel)
    
    # Object = SAM mask - hand mask
    object_segment_mask = cv2.bitwise_and(sam_mask, cv2.bitwise_not(hand_segment_mask))
    
    # Làm sạch object mask
    object_segment_mask = cv2.morphologyEx(object_segment_mask, cv2.MORPH_CLOSE, kernel)
    object_segment_mask = cv2.morphologyEx(object_segment_mask, cv2.MORPH_OPEN, kernel)

    step5_frame = np.zeros_like(frame)
    hand_colored = frame.copy()
    hand_colored[:, :, 0] = hand_colored[:, :, 0] // 2
    hand_colored[:, :, 1] = np.clip(hand_colored[:, :, 1] * 1.3, 0, 255).astype(np.uint8)
    step5_frame = np.where(hand_segment_mask[:, :, None] > 0, hand_colored, step5_frame)

    object_colored = frame.copy()
    object_colored[:, :, 0] = np.clip(object_colored[:, :, 0] * 1.3, 0, 255).astype(np.uint8)
    object_colored[:, :, 1] = object_colored[:, :, 1] // 2
    object_colored[:, :, 2] = np.clip(object_colored[:, :, 2] * 1.3, 0, 255).astype(np.uint8)
    step5_frame = np.where(object_segment_mask[:, :, None] > 0, object_colored, step5_frame)

    hand_contours, _ = cv2.findContours(hand_segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    object_contours, _ = cv2.findContours(object_segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Vẽ hand contour
    cv2.drawContours(step5_frame, hand_contours, -1, (0, 255, 0), 2)
    
    # CHỈ vẽ object contours có area > 100 (giống như filter cho label)
    filtered_object_contours = []
    if len(object_contours) > 0:
        for contour in object_contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Lọc nhiễu
                filtered_object_contours.append(contour)
    cv2.drawContours(step5_frame, filtered_object_contours, -1, (0, 0, 255), 2)

    if len(hand_contours) > 0:
        M = cv2.moments(hand_contours[0])
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(step5_frame, "HAND", (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if len(filtered_object_contours) > 0:
        for contour in filtered_object_contours:
            area = cv2.contourArea(contour)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(step5_frame, "OBJECT", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Step 7: detect inner holes for objects
    # Đơn giản hóa: chỉ dùng SAM mask, bỏ convex hull từ landmarks
    step7_frame = frame.copy()
    sam_mask_copy = sam_mask.copy()
    
    # Làm sạch SAM mask nhẹ để tìm holes tốt hơn
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sam_mask_copy = cv2.morphologyEx(sam_mask_copy, cv2.MORPH_CLOSE, kernel)
    
    # Tìm contours với RETR_CCOMP để phát hiện inner holes
    contours_step7, hierarchy = cv2.findContours(sam_mask_copy, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    object_count = 0
    
    if hierarchy is not None and len(contours_step7) > 0:
        # Vẽ hand contour (external) - viền xanh lá
        for i, contour in enumerate(contours_step7):
            if hierarchy[0][i][3] == -1:  # External contour (hand)
                cv2.drawContours(step7_frame, [contour], -1, (0, 255, 0), 2)
                cv2.putText(step7_frame, "Hand Contour", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detect holes (vật bên trong hand)
        for i, contour in enumerate(contours_step7):
            if hierarchy[0][i][3] >= 0:  # Hole (vật bên trong hand)
                area = cv2.contourArea(contour)
                
                # Lọc nhiễu: giữ threshold vừa phải
                if area > 300:  # Giảm xuống để giữ object nhỏ hơn
                    obj_x, obj_y, obj_w, obj_h = cv2.boundingRect(contour)
                    
                    # Filter objects quá nhỏ
                    if obj_w < 20 or obj_h < 20:
                        continue
                    
                    # Filter aspect ratio bất thường (khe ngón tay thường dài/hẹp)
                    aspect_ratio = obj_w / max(obj_h, 1)
                    if aspect_ratio > 6 or aspect_ratio < 0.15:
                        continue  # Bỏ qua object quá dài/mảnh
                    
                    # Thêm filter: circularity - object thật thường có hình dạng compact hơn
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity < 0.10:  # Quá dài/mảnh → khe ngón tay
                            continue
                    
                    object_count += 1
                    
                    # Vẽ bbox màu đỏ
                    cv2.rectangle(step7_frame, (obj_x, obj_y), (obj_x + obj_w, obj_y + obj_h), (0, 0, 255), 3)
                    
                    # Vẽ contour của vật - viền tím
                    cv2.drawContours(step7_frame, [contour], -1, (255, 0, 255), 2)
                    
                    # Vẽ label
                    label = f"Object {object_count} ({area:.0f}px)"
                    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(step7_frame, (obj_x, obj_y - label_h - 10), (obj_x + label_w, obj_y), (0, 0, 255), -1)
                    cv2.putText(step7_frame, label, (obj_x, obj_y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return {
        "step2": processed_frame,
        "step3": step3_frame,
        "step4": step4_frame,
        "step5": step5_frame,
        "step7": step7_frame,
    }


def main():
    parser = argparse.ArgumentParser(description="Xử lý batch ảnh đã tách từ video: YOLO + MediaPipe + SAM")
    parser.add_argument("--input-dir", type=str, default=None, help="Thư mục chứa frames (mặc định: thư mục frames_* mới nhất trong recordings/)")
    parser.add_argument("--out", type=str, default=None, help="Thư mục output (mặc định: final_results/batch_<timestamp>)")
    parser.add_argument("--sam-checkpoint", type=str, default="models/sam_vit_b_01ec64.pth", help="Đường dẫn checkpoint SAM")
    parser.add_argument("--sam-type", type=str, default="vit_b", choices=["vit_b", "vit_l", "vit_h"], help="Loại SAM model")
    parser.add_argument("--yolo", type=str, default="models/hand_yolov8n.pt", help="Đường dẫn YOLOv8-hand model")
    args = parser.parse_args()

    input_dir = args.input_dir or find_latest_frames_dir("recordings")
    if input_dir is None or not os.path.isdir(input_dir):
        print("Không tìm thấy thư mục frames. Hãy truyền --input-dir.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("final_results", f"batch_{timestamp}")
    ensure_dir(out_dir)

    # Init models
    print("Đang tải YOLOv8-hand...")
    yolo_hand_model = YOLO(args.yolo)
    print("YOLO loaded!")

    print("Đang khởi tạo MediaPipe Hands...")
    mp_hands = mp.solutions.hands
    hands_detector = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    print("Đang tải SAM...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print(f"SAM loaded on {device}")

    # Collect images
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_dir, ext)))
    files.sort()
    if not files:
        print(f"Không có ảnh trong: {input_dir}")
        return

    print(f"Sẽ xử lý {len(files)} ảnh từ: {input_dir}")

    for idx, path in enumerate(files, start=1):
        img = cv2.imread(path)
        if img is None:
            print(f"Bỏ qua (không đọc được): {path}")
            continue
        base = os.path.splitext(os.path.basename(path))[0]
        print(f"[{idx}/{len(files)}] Xử lý: {base}")

        outputs = process_image(img, yolo_hand_model, hands_detector, predictor)

        # Save outputs with suffixes
        cv2.imwrite(os.path.join(out_dir, f"{base}_1.jpg"), img)
        cv2.imwrite(os.path.join(out_dir, f"{base}_2.jpg"), outputs["step2"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_3.jpg"), outputs["step3"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_4.jpg"), outputs["step4"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_5.jpg"), outputs["step5"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_7.jpg"), outputs["step7"]) 

    hands_detector.close()
    print(f"Hoàn thành. Kết quả lưu tại: {out_dir}")


if __name__ == "__main__":
    main()


