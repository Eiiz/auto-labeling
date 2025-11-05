import cv2
import os
import argparse
from datetime import datetime


def find_all_cameras(max_index=10):
    """Find all available cameras and return list of working indices"""
    available_cameras = []
    for cam_idx in range(max_index + 1):
        test_cap = cv2.VideoCapture(cam_idx)
        if test_cap.isOpened():
            ret, _ = test_cap.read()
            if ret:
                available_cameras.append(cam_idx)
            test_cap.release()
    return available_cameras


def find_webcam():
    """Try to find working webcam by testing indices 0-10"""
    available_cameras = find_all_cameras()
    if not available_cameras:
        return None, []
    
    # Prioritize: index 1 (USB) > index 0 (built-in) > others
    if 1 in available_cameras:
        return 1, available_cameras
    elif 0 in available_cameras:
        return 0, available_cameras
    else:
        return available_cameras[0], available_cameras


def main():
    parser = argparse.ArgumentParser(description="Record video from webcam")
    parser.add_argument("--camera", type=int, default=None, 
                       help="Camera index (default: auto-detect, USB webcam prioritized)")
    args = parser.parse_args()
    
    # Find webcam
    if args.camera is not None:
        # Use specified camera index
        camera_index = args.camera
        print(f"Sử dụng camera index: {camera_index}")
        
        # Test if camera works
        test_cap = cv2.VideoCapture(camera_index)
        if not test_cap.isOpened():
            print(f"✗ Không thể mở camera {camera_index}")
            return
        ret, _ = test_cap.read()
        test_cap.release()
        if not ret:
            print(f"✗ Camera {camera_index} không thể đọc frame")
            return
        print(f"✓ Camera {camera_index} hoạt động tốt!")
    else:
        # Auto-detect
        camera_index, available_cameras = find_webcam()
        if camera_index is None:
            print("✗ Không tìm thấy webcam nào hoạt động.")
            print("\nGợi ý:")
            print("  - Kiểm tra webcam USB đã được cắm chưa")
            print("  - Thử chỉ định camera index thủ công:")
            print("    python modules/record_webcam.py --camera 0")
            print("    python modules/record_webcam.py --camera 1")
            return
        
        print(f"✓ Tìm thấy webcam tại index {camera_index}")
        if len(available_cameras) > 1:
            print(f"  (Tìm thấy {len(available_cameras)} camera: {available_cameras})")
            print(f"  Đang dùng camera index {camera_index}")
            print(f"  Để chọn camera khác: python modules/record_webcam.py --camera <index>")
    
    output_dir = "recordings"
    os.makedirs(output_dir, exist_ok=True)

    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Không thể mở webcam.")
        return

    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30  # fallback

    # Initialize variables
    is_recording = False
    writer = None
    output_path = None

    print("\n=== HƯỚNG DẪN ===")
    print("Nhấn 'o' để BẮT ĐẦU/NGỪNG ghi hình")
    print("Nhấn 'q' để thoát chương trình")
    print("==================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể đọc khung hình từ webcam.")
            break

        # Draw status on frame
        if is_recording:
            color = (0, 0, 255)  # Red
            status_text = "RECORDING"
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            # Draw red circle indicator
            cv2.circle(frame, (width - 20, 20), 10, color, -1)
        else:
            color = (0, 255, 0)  # Green
            status_text = "STANDBY"
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Show preview
        cv2.imshow("Webcam", frame)

        # Write to file if recording
        if is_recording and writer is not None:
            writer.write(frame)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('o'):
            if not is_recording:
                # Start recording
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = os.path.join(output_dir, f"webcam_{timestamp}.avi")
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                
                if writer.isOpened():
                    is_recording = True
                    print(f"\n[Bắt đầu ghi hình] → {output_path}")
                else:
                    print("Lỗi: Không thể khởi tạo VideoWriter.")
            else:
                # Stop recording
                is_recording = False
                if writer is not None:
                    writer.release()
                    writer = None
                    print(f"[Ngừng ghi hình] → Đã lưu: {output_path}\n")
        
        if key == ord('q'):
            break

    # Cleanup
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("Đã thoát chương trình.")


if __name__ == "__main__":
    main()


