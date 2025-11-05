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

    # Step 5: Tạo convex hull từ MediaPipe landmarks và vẽ lên ảnh 4
    step5_frame = step4_frame.copy()
    hull_contour = None
    wrist_point = None
    palm_center = None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Lấy tất cả landmarks
            landmark_points = []
            for landmark in hand_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                if 0 <= x < w and 0 <= y < h:
                    landmark_points.append([x, y])
            
            # Lấy wrist point (landmark 0)
            wrist_landmark = hand_landmarks.landmark[0]
            wrist_point = np.array([int(wrist_landmark.x * w), int(wrist_landmark.y * h)])
            
            # Tính palm center (trung bình của landmarks 0, 5, 9, 13, 17 - base của các ngón)
            palm_landmarks_idx = [0, 5, 9, 13, 17]
            palm_points = []
            for idx in palm_landmarks_idx:
                lm = hand_landmarks.landmark[idx]
                palm_points.append([int(lm.x * w), int(lm.y * h)])
            palm_center = np.mean(palm_points, axis=0).astype(int)
            
            if len(landmark_points) >= 3:
                # Tạo convex hull từ landmarks
                landmark_points = np.array(landmark_points)
                hull_contour = cv2.convexHull(landmark_points)
                
                # Vẽ hull lên ảnh 5 (màu xanh lá, thickness 2)
                cv2.drawContours(step5_frame, [hull_contour], -1, (0, 255, 0), 2)

    # Step 6: Phân tích holes - phân biệt vật thể vs rãnh tay
    print("Step 6 - Hole Classification (Object vs Finger Gaps)...")
    step6_frame = step4_frame.copy()
    
    if hull_contour is not None and results.multi_hand_landmarks:
        # Tạo hull mask (filled)
        hull_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull_contour, 255)
        
        # Tạo SAM hand mask
        gray_step4 = cv2.cvtColor(step4_frame, cv2.COLOR_BGR2GRAY)
        _, sam_mask = cv2.threshold(gray_step4, 1, 255, cv2.THRESH_BINARY)
        
        # Holes = Hull ∩ NOT(SAM mask)
        holes_mask = cv2.bitwise_and(hull_mask, cv2.bitwise_not(sam_mask))
        
        # Tìm contours của holes
        hole_contours, _ = cv2.findContours(holes_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Phân loại holes
        object_holes = []  # Vật thể
        object_holes_refined = []  # Vật thể đã refine
        finger_gaps = []   # Rãnh ngón tay
        
        for contour in hole_contours:
            area = cv2.contourArea(contour)
            
            # Bỏ qua holes quá nhỏ (nhiễu)
            if area < 100:
                continue
            
            # Tính centroid của hole
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            hole_center = np.array([cx, cy])
            
            # Tính các features để phân loại
            # 1. Khoảng cách đến palm center (càng gần = càng có khả năng là vật thể)
            dist_to_palm = np.linalg.norm(hole_center - palm_center)
            
            # 2. Khoảng cách đến wrist (càng xa wrist = càng có khả năng là rãnh ngón)
            dist_to_wrist = np.linalg.norm(hole_center - wrist_point)
            
            # 3. Tỷ lệ khoảng cách
            palm_to_wrist_dist = np.linalg.norm(palm_center - wrist_point)
            
            # 4. Aspect ratio (width/height) - rãnh tay thường dài hẹp
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if height > 0:
                aspect_ratio = max(width, height) / min(width, height)
            else:
                aspect_ratio = 1.0
            
            # 5. Solidity (area / convex hull area) - object đặc hơn
            hull_contour_hole = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull_contour_hole)
            if hull_area > 0:
                solidity = area / hull_area
            else:
                solidity = 1.0
            
            # 6. Vị trí Y so với palm center (holes ở trên = finger gaps)
            y_diff = hole_center[1] - palm_center[1]  # Dương = dưới palm, âm = trên palm
            
            # Heuristic phân loại (cải tiến):
            is_object = False
            
            if palm_to_wrist_dist > 0:
                ratio_to_palm = dist_to_palm / palm_to_wrist_dist
                
                # Rule 1: Hole LỚN ở gần palm center
                if ratio_to_palm < 0.7 and area > 2000:
                    is_object = True
                
                # Rule 2: Hole trung bình, gần palm, KHÔNG phải dạng dài hẹp
                elif ratio_to_palm < 0.9 and area > 1000 and aspect_ratio < 3.0:
                    is_object = True
                
                # Rule 3: Hole rất lớn, solidity cao (đặc), dù xa hơn vẫn là object
                elif area > 3000 and solidity > 0.7:
                    is_object = True
                
                # Rule 4: Loại trừ finger gaps - dài hẹp, nhỏ, ở phía trên palm
                elif aspect_ratio > 4.0 or (area < 800 and y_diff < 0):
                    is_object = False
                
                # Rule 5: Holes nhỏ ở xa palm center = finger gap
                elif area < 1500 and ratio_to_palm > 1.0:
                    is_object = False
            
            # Debug: print features
            classification = "OBJECT" if is_object else "FINGER_GAP"
            print(f"    Hole: area={area:.0f}px, "
                  f"ratio_to_palm={ratio_to_palm:.2f}, "
                  f"aspect={aspect_ratio:.2f}, "
                  f"solidity={solidity:.2f}, "
                  f"y_diff={y_diff:.0f} → {classification}")
            
            if is_object:
                object_holes.append(contour)
                
                # Refine hole - loại bỏ background pixels (outliers)
                hole_mask_single = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(hole_mask_single, [contour], -1, 255, -1)
                
                # Lấy pixels trong hole
                hole_pixels_bgr = frame[hole_mask_single > 0]
                
                if len(hole_pixels_bgr) > 10:
                    # Chuyển sang LAB
                    hole_pixels_lab = cv2.cvtColor(hole_pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
                    
                    # Tính median và std
                    median_lab = np.median(hole_pixels_lab, axis=0)
                    std_lab = np.std(hole_pixels_lab, axis=0)
                    
                    # Threshold để loại outliers (3*std rule)
                    threshold_refine = median_lab + 3 * std_lab
                    threshold_refine_low = median_lab - 3 * std_lab
                    
                    # Tạo refined mask
                    refined_mask = np.zeros((h, w), dtype=np.uint8)
                    hole_coords = np.argwhere(hole_mask_single > 0)
                    
                    for py, px in hole_coords:
                        pixel_lab = cv2.cvtColor(frame[py:py+1, px:px+1], cv2.COLOR_BGR2LAB)[0, 0]
                        
                        # Giữ pixel nếu gần median
                        if np.all(pixel_lab >= threshold_refine_low) and np.all(pixel_lab <= threshold_refine):
                            refined_mask[py, px] = 255
                    
                    # Morphology cleanup - remove small holes
                    kernel_refine = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel_refine)
                    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel_refine)
                    
                    # Erode một chút để chắc chắn không có background
                    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                    refined_mask = cv2.erode(refined_mask, kernel_erode, iterations=1)
                    
                    # Find refined contours
                    refined_contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # Lấy contour lớn nhất
                    if refined_contours:
                        largest_refined = max(refined_contours, key=cv2.contourArea)
                        if cv2.contourArea(largest_refined) > 100:
                            object_holes_refined.append(largest_refined)
                            print(f"    Refined hole: {area:.0f}px → {cv2.contourArea(largest_refined):.0f}px")
                        else:
                            object_holes_refined.append(contour)
                    else:
                        object_holes_refined.append(contour)
                else:
                    object_holes_refined.append(contour)
            else:
                finger_gaps.append(contour)
        
        # Vẽ lên step6_frame
        # Vẽ hull (xanh lá)
        cv2.drawContours(step6_frame, [hull_contour], -1, (0, 255, 0), 2)
        
        # Vẽ object holes (ĐỎ - filled với alpha) - dùng refined
        for contour in object_holes_refined:
            # Tạo mask cho hole này
            hole_mask_single = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(hole_mask_single, [contour], -1, 255, -1)
            
            # Vẽ overlay màu đỏ
            step6_frame[:, :, 2] = np.where(hole_mask_single > 0, 
                                            np.clip(step6_frame[:, :, 2] + 100, 0, 255), 
                                            step6_frame[:, :, 2])
            
            # Vẽ viền đỏ
            cv2.drawContours(step6_frame, [contour], -1, (0, 0, 255), 3)
            
            # Label với thông tin chi tiết
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                area = cv2.contourArea(contour)
                cv2.putText(step6_frame, f"Object ({area:.0f}px)", (cx-60, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Vẽ finger gaps (XANH DƯƠNG - chỉ viền)
        for contour in finger_gaps:
            cv2.drawContours(step6_frame, [contour], -1, (255, 100, 0), 2)
            
            # Label nhỏ hơn
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                area = cv2.contourArea(contour)
                cv2.putText(step6_frame, f"Gap ({area:.0f})", (cx-30, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 100, 0), 1)
        
        # Vẽ palm center (màu vàng)
        cv2.circle(step6_frame, tuple(palm_center), 8, (0, 255, 255), -1)
        cv2.putText(step6_frame, "Palm Center", tuple(palm_center + [10, -10]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Vẽ wrist (màu tím)
        cv2.circle(step6_frame, tuple(wrist_point), 6, (255, 0, 255), -1)
        
        # Statistics
        cv2.putText(step6_frame, f"Object Holes: {len(object_holes)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(step6_frame, f"Finger Gaps: {len(finger_gaps)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
        
        print(f"  Classification result: {len(object_holes)} objects (refined: {len(object_holes_refined)}), {len(finger_gaps)} finger gaps")
    else:
        object_holes = []
        object_holes_refined = []

    # Step 7: Region Growing - mở rộng object từ holes (dùng refined holes)
    print("Step 7 - Region Growing from Object Holes...")
    step7_frame = frame.copy()
    final_object_mask = np.zeros((h, w), dtype=np.uint8)
    
    if len(object_holes_refined) > 0:
        # Chuyển ảnh gốc sang LAB color space (tốt hơn cho color similarity)
        lab_image = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        
        # Tạo skin mask để exclude (tránh lan sang da tay)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Tạo spatial limit mask (hand region + margin lớn để object có thể nhô ra)
        if hull_contour is not None:
            spatial_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(spatial_mask, [hull_contour], -1, 255, -1)
            # Dilate để mở rộng vùng tìm kiếm
            kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (150, 150))
            spatial_mask = cv2.dilate(spatial_mask, kernel_large)
        else:
            spatial_mask = np.ones((h, w), dtype=np.uint8) * 255
        
        from collections import deque
        
        # Process mỗi object hole (dùng refined holes)
        for idx, hole_contour in enumerate(object_holes_refined, 1):
            print(f"  Processing object hole {idx}/{len(object_holes_refined)}...")
            
            # Tạo mask cho hole này
            hole_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(hole_mask, [hole_contour], -1, 255, -1)
            
            # QUAN TRỌNG: Toàn bộ hole = object (chắc chắn 100%)
            object_mask = hole_mask.copy()
            
            # Lấy màu tham chiếu từ hole (LAB)
            # Dùng median để robust hơn với outliers
            hole_pixels = lab_image[hole_mask > 0]
            if len(hole_pixels) == 0:
                continue
            
            ref_lab = np.median(hole_pixels, axis=0)
            # Tính std để adaptive threshold
            std_lab = np.std(hole_pixels, axis=0)
            
            # Adaptive threshold: tăng mạnh để lan toàn bộ vật
            base_threshold = np.array([35.0, 40.0, 40.0])  # (L, A, B) - Tăng mạnh từ 25,30,30
            adaptive_factor = 1.0 + np.mean(std_lab) / 40.0  # Tăng nhanh hơn (từ /50 → /40)
            adaptive_factor = min(adaptive_factor, 3.0)  # Cap ở 3.0x (tăng từ 2.5)
            threshold = base_threshold * adaptive_factor
            
            print(f"    Ref LAB: {ref_lab}, Threshold: {threshold}")
            
            # Region growing với BFS - CHỈ LAN RA NGOÀI HOLE
            visited = np.zeros((h, w), dtype=bool)
            
            # Seed points: TẤT CẢ boundary pixels của hole (lan ra ngoài)
            # Dilate hole một chút để lấy boundary bên ngoài
            kernel_boundary = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            hole_dilated = cv2.dilate(hole_mask, kernel_boundary, iterations=1)
            boundary_mask = cv2.bitwise_xor(hole_dilated, hole_mask)
            
            # Lấy tất cả boundary pixels làm seed
            boundary_points = np.argwhere(boundary_mask > 0)
            
            queue = deque()
            for py, px in boundary_points:
                queue.append((px, py))
            
            # Mark hole pixels as visited (đã là object rồi, không cần xử lý lại)
            visited[hole_mask > 0] = True
            
            print(f"    Starting from {len(boundary_points)} boundary pixels...")
            
            # BFS - lan ra ngoài hole
            processed_count = 0
            grown_count = 0
            max_processed = 100000  # Tăng limit để cover toàn bộ object (từ 50k → 100k)
            
            while queue and processed_count < max_processed:
                x, y = queue.popleft()
                processed_count += 1
                
                if visited[y, x]:
                    continue
                visited[y, x] = True
                
                # Check spatial constraint
                if spatial_mask[y, x] == 0:
                    continue
                
                # Check không phải da tay (nới lỏng để không bỏ sót object)
                # Skip check này vì refined hole đã loại background rồi
                # if skin_mask[y, x] > 0:
                #     continue
                
                # Color similarity check
                pixel_lab = lab_image[y, x]
                diff = np.abs(pixel_lab - ref_lab)
                
                if (diff[0] <= threshold[0] and 
                    diff[1] <= threshold[1] and 
                    diff[2] <= threshold[2]):
                    
                    object_mask[y, x] = 255
                    grown_count += 1
                    
                    # Add 8-connected neighbors (dùng 8-connected để lan mạnh hơn)
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx == 0 and dy == 0:
                                continue
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                                queue.append((nx, ny))
            
            hole_size = np.sum(hole_mask > 0)
            final_size = np.sum(object_mask > 0)
            print(f"    Processed {processed_count} pixels, grown: {hole_size}px → {final_size}px (+{grown_count}px)")
            
            # Merge vào final mask
            final_object_mask = cv2.bitwise_or(final_object_mask, object_mask)
        
        # Post-processing: morphology cleanup
        print("  Post-processing...")
        
        # 1. Close holes nhỏ trong object (tăng kernel size)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        final_object_mask = cv2.morphologyEx(final_object_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        
        # 2. Dilate để connect các phần gần nhau
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        final_object_mask = cv2.dilate(final_object_mask, kernel_dilate, iterations=1)
        
        # 3. Remove noise nhỏ
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        final_object_mask = cv2.morphologyEx(final_object_mask, cv2.MORPH_OPEN, kernel_open)
        
        # 4. Erode lại một chút để về kích thước gần gốc
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        final_object_mask = cv2.erode(final_object_mask, kernel_erode, iterations=1)
        
        # 5. Smooth edges
        final_object_mask = cv2.GaussianBlur(final_object_mask, (7, 7), 0)
        _, final_object_mask = cv2.threshold(final_object_mask, 127, 255, cv2.THRESH_BINARY)
        
        # Visualization
        # Find contours of expanded objects
        all_contours, _ = cv2.findContours(final_object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours - chỉ giữ những contours đủ lớn (>1000px)
        min_contour_area = 1000
        expanded_contours = [c for c in all_contours if cv2.contourArea(c) > min_contour_area]
        
        print(f"  Filtered {len(all_contours)} contours → {len(expanded_contours)} valid objects (area > {min_contour_area}px)")
        
        # Overlay màu cyan/aqua cho objects
        object_overlay = frame.copy()
        object_overlay[:, :, 0] = np.clip(object_overlay[:, :, 0] * 1.3, 0, 255).astype(np.uint8)
        object_overlay[:, :, 1] = np.clip(object_overlay[:, :, 1] * 1.2, 0, 255).astype(np.uint8)
        step7_frame = np.where(final_object_mask[:, :, None] > 0, object_overlay, step7_frame)
        
        # Vẽ contours (màu vàng) - chỉ vẽ contours lớn
        cv2.drawContours(step7_frame, expanded_contours, -1, (0, 255, 255), 3)
        
        # Vẽ original holes (màu đỏ nhạt) để so sánh - dùng refined holes
        cv2.drawContours(step7_frame, object_holes_refined, -1, (100, 100, 255), 2)
        
        # Labels - chỉ cho objects đủ lớn
        for contour in expanded_contours:
            area = cv2.contourArea(contour)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(step7_frame, f"Object ({area:.0f}px)", (cx-60, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Statistics
        total_area = np.sum(final_object_mask > 0)
        cv2.putText(step7_frame, f"Objects: {len(expanded_contours)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(step7_frame, f"Total area: {total_area}px", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        print(f"  Region growing complete: {len(expanded_contours)} objects, total area {total_area}px")

    return {
        "step2": processed_frame,
        "step3": step3_frame,
        "step4": step4_frame,
        "step5": step5_frame,
        "step6": step6_frame,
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

        # Save outputs with suffixes (1-7)
        cv2.imwrite(os.path.join(out_dir, f"{base}_1.jpg"), img)
        cv2.imwrite(os.path.join(out_dir, f"{base}_2.jpg"), outputs["step2"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_3.jpg"), outputs["step3"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_4.jpg"), outputs["step4"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_5.jpg"), outputs["step5"]) 
        cv2.imwrite(os.path.join(out_dir, f"{base}_6.jpg"), outputs["step6"])
        cv2.imwrite(os.path.join(out_dir, f"{base}_7.jpg"), outputs["step7"])

    hands_detector.close()
    print(f"Hoàn thành. Kết quả lưu tại: {out_dir}")


if __name__ == "__main__":
    main()


