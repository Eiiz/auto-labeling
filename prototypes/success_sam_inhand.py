import cv2
import mediapipe as mp
import os
import numpy as np
from datetime import datetime
import torch
from segment_anything import sam_model_registry, SamPredictor
from ultralytics import YOLO

# Khởi tạo YOLOv8-hand model
print("Đang load YOLOv8-hand model...")
yolo_hand_model = YOLO("models/hand_yolov8n.pt")
print("YOLOv8-hand model loaded!")

# Khởi tạo MediaPipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Khởi tạo hands detector
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Khởi tạo SAM model (vit_b - nhỏ nhất)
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

print("Nhấn 's' để capture và xử lý ảnh, 'q' để thoát")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Không thể đọc camera")
        break
    
    # Chuyển đổi BGR sang RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect hands
    results = hands.process(rgb_frame)
    
    # Hiển thị
    cv2.imshow('Hand Detection', frame)
    
    # Xử lý phím nhấn
    key = cv2.waitKey(1) & 0xFF
    
    # Nhấn 's' để capture và xử lý ảnh
    if key == ord('s'):
        capture_count += 1
        
        # Tạo folder process mới cho mỗi lần capture
        process_folder = f"process_steps/process_{capture_count}"
        os.makedirs(process_folder, exist_ok=True)
        
        # STEP 1: Lưu ảnh gốc
        step1_file = f"{process_folder}/1.jpg"
        cv2.imwrite(step1_file, frame)
        print(f"Step 1 - Đã lưu ảnh gốc: {step1_file}")
        
        # STEP 2: Dùng YOLOv8-hand để detect bbox, sau đó MediaPipe vẽ landmarks
        # Tạo bản copy để vẽ
        processed_frame = frame.copy()
        h, w, c = frame.shape
        
        # Detect hands bằng YOLOv8
        yolo_results = yolo_hand_model(frame, verbose=False)
        hand_boxes = []  # Lưu các bbox từ YOLO để dùng cho Step 3
        
        # Vẽ bounding box từ YOLO và landmarks từ MediaPipe
        for result in yolo_results:
            boxes = result.boxes
            for box in boxes:
                # Lấy tọa độ bbox
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = float(box.conf[0])
                
                # Lưu bbox để dùng cho Step 3
                hand_boxes.append((x1, y1, x2, y2))
                
                # Vẽ bbox màu xanh lá từ YOLO
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(processed_frame, f"Hand {conf:.2f}", (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Vẽ hand landmarks từ MediaPipe
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Vẽ landmarks và connections
                mp_drawing.draw_landmarks(
                    processed_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
        
        step2_file = f"{process_folder}/2.jpg"
        cv2.imwrite(step2_file, processed_frame)
        print(f"Step 2 - Đã lưu ảnh với YOLO bbox và MediaPipe landmarks: {step2_file}")
        
        # STEP 3: Remove background, chỉ giữ vùng bbox từ YOLOv8
        # Tạo ảnh đen cùng kích thước
        step3_frame = np.zeros_like(frame)
        
        # Copy vùng bounding box từ YOLO vào ảnh đen
        for (x1, y1, x2, y2) in hand_boxes:
            # Mở rộng bbox một chút để capture cả vật dài hơn tay
            pad = 50
            x1_padded = max(0, x1 - pad)
            x2_padded = min(w, x2 + pad)
            y1_padded = max(0, y1 - pad)
            y2_padded = min(h, y2 + pad)
            
            # Copy vùng bbox từ ảnh gốc
            step3_frame[y1_padded:y2_padded, x1_padded:x2_padded] = frame[y1_padded:y2_padded, x1_padded:x2_padded]
        
        step3_file = f"{process_folder}/3.jpg"
        cv2.imwrite(step3_file, step3_frame)
        print(f"Step 3 - Đã lưu ảnh remove background (chỉ giữ YOLO bbox): {step3_file}")
        
        # STEP 4: Dùng SAM để segment CHỈ HAND (không lấy vật)
        print("Step 4 - Đang chạy SAM để segment hand only...")
        
        # Set image cho SAM
        predictor.set_image(rgb_frame)
        
        # Tạo skin mask để filter landmarks
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask_full = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Tạo mask tổng hợp
        step4_frame = np.zeros_like(frame)
        
        # Sử dụng bbox từ YOLO và landmarks từ MediaPipe cho SAM
        if hand_boxes and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Lấy CHỈ các landmarks trên vùng da (không lấy landmarks trên vật)
                points = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    
                    # Kiểm tra xem landmark có nằm trên vùng da không
                    if 0 <= x < w and 0 <= y < h:
                        if skin_mask_full[y, x] > 0:  # Chỉ lấy landmarks trên da
                            points.append([x, y])
                
                # Nếu có đủ skin points thì mới chạy SAM
                if len(points) >= 5:
                    input_points = np.array(points)
                    input_labels = np.ones(len(points))  # 1 = foreground
                    
                    # Predict với SAM
                    masks, scores, logits = predictor.predict(
                        point_coords=input_points,
                        point_labels=input_labels,
                        multimask_output=False
                    )
                    
                    # Lấy mask tốt nhất
                    mask = masks[0]
                    
                    # Apply mask lên ảnh gốc
                    mask_3channel = np.stack([mask] * 3, axis=-1)
                    temp = np.where(mask_3channel, frame, 0)
                    step4_frame = cv2.bitwise_or(step4_frame, temp.astype(np.uint8))
        
        step4_file = f"{process_folder}/4.jpg"
        cv2.imwrite(step4_file, step4_frame)
        print(f"Step 4 - Đã lưu ảnh SAM segmentation (hand only): {step4_file}")
        
        # STEP 5: Tách 2 segments - Tay (skin) và Vật (non-skin) từ Step 4
        print("Step 5 - Đang tách segment tay và vật...")
        
        # Chuyển sang YCrCb color space để detect skin
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Định nghĩa range cho skin color trong YCrCb
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        
        # Tạo mask cho skin trên toàn ảnh
        skin_mask_full = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Apply morphological operations để làm sạch
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask_full = cv2.morphologyEx(skin_mask_full, cv2.MORPH_CLOSE, kernel)
        skin_mask_full = cv2.morphologyEx(skin_mask_full, cv2.MORPH_OPEN, kernel)
        
        # Tạo mask từ Step 4 (SAM segmentation)
        gray_step4 = cv2.cvtColor(step4_frame, cv2.COLOR_BGR2GRAY)
        _, sam_mask = cv2.threshold(gray_step4, 1, 255, cv2.THRESH_BINARY)
        
        # Segment 1: Tay = SAM mask ∩ Skin mask
        hand_segment_mask = cv2.bitwise_and(sam_mask, skin_mask_full)
        
        # Segment 2: Vật = SAM mask - Skin mask
        object_segment_mask = cv2.bitwise_and(sam_mask, cv2.bitwise_not(skin_mask_full))
        
        # Làm sạch object mask
        object_segment_mask = cv2.morphologyEx(object_segment_mask, cv2.MORPH_CLOSE, kernel)
        object_segment_mask = cv2.morphologyEx(object_segment_mask, cv2.MORPH_OPEN, kernel)
        
        # Tạo ảnh kết quả với 2 segments màu khác nhau
        step5_frame = np.zeros_like(frame)
        
        # Vẽ segment tay (màu xanh lá nhạt overlay)
        hand_colored = frame.copy()
        hand_colored[:, :, 0] = hand_colored[:, :, 0] // 2  # Giảm Blue
        hand_colored[:, :, 1] = np.clip(hand_colored[:, :, 1] * 1.3, 0, 255).astype(np.uint8)  # Tăng Green
        step5_frame = np.where(hand_segment_mask[:, :, None] > 0, hand_colored, step5_frame)
        
        # Vẽ segment vật (màu đỏ nhạt overlay)
        object_colored = frame.copy()
        object_colored[:, :, 0] = np.clip(object_colored[:, :, 0] * 1.3, 0, 255).astype(np.uint8)  # Tăng Blue (trong BGR)
        object_colored[:, :, 1] = object_colored[:, :, 1] // 2  # Giảm Green
        object_colored[:, :, 2] = np.clip(object_colored[:, :, 2] * 1.3, 0, 255).astype(np.uint8)  # Tăng Red
        step5_frame = np.where(object_segment_mask[:, :, None] > 0, object_colored, step5_frame)
        
        # Vẽ contours để phân biệt rõ 2 segments
        hand_contours, _ = cv2.findContours(hand_segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        object_contours, _ = cv2.findContours(object_segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        cv2.drawContours(step5_frame, hand_contours, -1, (0, 255, 0), 2)  # Tay: viền xanh lá
        cv2.drawContours(step5_frame, object_contours, -1, (0, 0, 255), 2)  # Vật: viền đỏ
        
        # Thêm labels
        if len(hand_contours) > 0:
            M = cv2.moments(hand_contours[0])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(step5_frame, "HAND", (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if len(object_contours) > 0:
            for contour in object_contours:
                area = cv2.contourArea(contour)
                if area > 100:  # Lọc nhiễu
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.putText(step5_frame, "OBJECT", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        step5_file = f"{process_folder}/5.jpg"
        cv2.imwrite(step5_file, step5_frame)
        print(f"Step 5 - Đã lưu ảnh 2 segments (tay màu xanh, vật màu đỏ): {step5_file}")
        
        # STEP 6: Bỏ qua (thừa) - Step 7 đã detect object tốt hơn
        
        # STEP 7: Detect vật bằng cách tìm "lỗ trống" BÊN TRONG hand segment
        print("Step 7 - Đang detect vật từ lỗ trống BÊN TRONG hand...")
        
        # Tạo ảnh kết quả từ ảnh gốc
        step7_frame = frame.copy()
        
        # Lấy hand segment mask từ Step 5
        hand_segment_mask_copy = hand_segment_mask.copy()
        
        # Tìm contours với hierarchy để detect holes (lỗ bên trong)
        # RETR_CCOMP trả về 2-level hierarchy: external và holes
        hand_contours_step7, hierarchy = cv2.findContours(hand_segment_mask_copy, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        object_count = 0
        
        if hierarchy is not None and len(hand_contours_step7) > 0:
            # Vẽ hand contour (màu xanh lá)
            for i, contour in enumerate(hand_contours_step7):
                # hierarchy[0][i] = [Next, Previous, First_Child, Parent]
                # Nếu Parent = -1 → đây là external contour (hand)
                # Nếu Parent >= 0 → đây là hole (vật bên trong hand)
                
                if hierarchy[0][i][3] == -1:  # External contour (hand)
                    cv2.drawContours(step7_frame, [contour], -1, (0, 255, 0), 2)
                    cv2.putText(step7_frame, "Hand Contour", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:  # Hole (vật bên trong)
                    area = cv2.contourArea(contour)
                    if area > 50:  # Lọc nhiễu nhỏ
                        object_count += 1
                        # Tính bounding box
                        obj_x, obj_y, obj_w, obj_h = cv2.boundingRect(contour)
                        
                        # Vẽ bbox màu đỏ
                        cv2.rectangle(step7_frame, (obj_x, obj_y), (obj_x + obj_w, obj_y + obj_h), (0, 0, 255), 3)
                        
                        # Vẽ contour của vật
                        cv2.drawContours(step7_frame, [contour], -1, (255, 0, 255), 2)  # Viền tím cho vật
                        
                        # Vẽ label
                        label = f"Object {object_count} ({area:.0f}px)"
                        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                        cv2.rectangle(step7_frame, (obj_x, obj_y - label_h - 10), (obj_x + label_w, obj_y), (0, 0, 255), -1)
                        cv2.putText(step7_frame, label, (obj_x, obj_y - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        
                        print(f"  → Detected object {object_count}: bbox=({obj_x},{obj_y},{obj_w},{obj_h}), area={area:.0f}px")
            
            print(f"  → Tổng số vật detect được: {object_count}")
        else:
            print("  → Không detect được hole trong hand")
        
        step7_file = f"{process_folder}/7.jpg"
        cv2.imwrite(step7_file, step7_frame)
        print(f"Step 7 - Đã lưu ảnh với object bbox (detect từ lỗ trống trong hand): {step7_file}")
        print(f"Hoàn thành process_{capture_count}!\n")
    
    # Nhấn 'q' để thoát
    if key == ord('q'):
        break

# Giải phóng resources
cap.release()
cv2.destroyAllWindows()
hands.close()

