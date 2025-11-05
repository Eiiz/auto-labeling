import argparse
import cv2
import os
import numpy as np
from datetime import datetime


def variance_of_laplacian(image):
    """Compute the Laplacian variance — higher means sharper."""
    return cv2.Laplacian(image, cv2.CV_64F).var()


def is_blurry(image, threshold=100.0):
    """
    Check if image is blurry using multiple methods.
    Returns True if blurry, False if sharp.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Laplacian variance (main method)
    laplacian_var = variance_of_laplacian(gray)
    
    # Method 2: Gradient magnitude (additional check)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2).mean()
    
    # Combine both methods (stricter check)
    # Laplacian < threshold OR gradient too low = blurry
    is_blur = laplacian_var < threshold or gradient_magnitude < (threshold * 0.3)
    
    return is_blur, laplacian_var, gradient_magnitude


def compute_frame_similarity(frame1, frame2):
    """
    Compute similarity between two frames focusing on center region.
    Returns similarity score 0-1 (1 = identical, 0 = completely different)
    """
    h, w = frame1.shape[:2]
    
    # Focus on center 60% (where hand typically is)
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    
    roi1 = frame1[y1:y2, x1:x2]
    roi2 = frame2[y1:y2, x1:x2]
    
    # Method 1: Histogram similarity (HSV for better color matching)
    hsv1 = cv2.cvtColor(roi1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(roi2, cv2.COLOR_BGR2HSV)
    
    hist1 = cv2.calcHist([hsv1], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1], None, [50, 60], [0, 180, 0, 256])
    
    cv2.normalize(hist1, hist1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    
    hist_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    # Method 2: Mean absolute difference
    gray1 = cv2.cvtColor(roi1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(roi2, cv2.COLOR_BGR2GRAY)
    mae = np.abs(gray1.astype(float) - gray2.astype(float)).mean()
    mae_normalized = 1.0 - min(mae / 50.0, 1.0)  # Normalize to 0-1
    
    # Combine both metrics (weighted average)
    similarity = (hist_corr * 0.7 + mae_normalized * 0.3)
    
    return similarity


def find_latest_video(directory: str) -> str | None:
    if not os.path.isdir(directory):
        return None
    candidates = []
    for name in os.listdir(directory):
        lower = name.lower()
        if lower.endswith((".avi", ".mp4", ".mov", ".mkv")):
            full = os.path.join(directory, name)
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


def extract_frames(
    video_path: str,
    output_dir: str,
    every: int = 1,
    min_interval_sec: float = 0.0,
    blur_threshold: float = 100.0,
    similarity_threshold: float = 0.85,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Không thể mở video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path}")
    print(f"Kích thước: {width}x{height} | FPS: {fps:.2f} | Tổng frame: {total_frames}")
    print(f"Lưu mỗi {every} frame vào: {output_dir}")
    if min_interval_sec > 0:
        print(f"Khoảng cách thời gian tối thiểu: {min_interval_sec:.2f}s")
    print(f"Ngưỡng lọc mờ (Laplacian): {blur_threshold:.2f}")
    print(f"Ngưỡng similarity (0-1, >=threshold sẽ bỏ qua): {similarity_threshold:.2f}")

    ensure_dir(output_dir)

    saved = 0
    skipped_blur = 0
    skipped_interval = 0
    skipped_similar = 0
    idx = 0
    last_saved_idx = -1
    last_saved_frame = None
    pad = len(str(max(total_frames, 1)))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        should_consider = (idx % every == 0)
        if should_consider:
            # Check 1: Minimum time interval
            if last_saved_idx >= 0 and min_interval_sec > 0:
                elapsed_sec = (idx - last_saved_idx) / fps
                if elapsed_sec < min_interval_sec:
                    skipped_interval += 1
                    idx += 1
                    continue

            # Check 2: Blur detection (improved with multiple methods)
            is_blur, lap_var, grad_mag = is_blurry(frame, blur_threshold)
            if is_blur:
                skipped_blur += 1
                idx += 1
                continue

            # Check 3: Similarity check (focus on center region)
            if last_saved_frame is not None:
                similarity = compute_frame_similarity(frame, last_saved_frame)
                if similarity >= similarity_threshold:
                    skipped_similar += 1
                    idx += 1
                    continue

            # Save frame if passed all checks
            filename = f"frame_{idx:0{pad}d}.jpg"
            path = os.path.join(output_dir, filename)
            cv2.imwrite(path, frame)
            saved += 1
            last_saved_idx = idx
            last_saved_frame = frame.copy()
            
            if saved % 20 == 0:
                print(f"Đã lưu {saved} frames... (Frame #{idx})")

        idx += 1

    cap.release()
    print(f"\n{'='*60}")
    print(f"Hoàn tất! Đã lưu {saved} frames vào: {output_dir}")
    print(f"{'='*60}")
    
    if skipped_blur > 0 or skipped_interval > 0 or skipped_similar > 0:
        print(f"\nThống kê bỏ qua:")
        if skipped_blur > 0:
            print(f"  ❌ Quá mờ (blur): {skipped_blur} frames")
        if skipped_similar > 0:
            print(f"  ❌ Quá giống nhau (similar): {skipped_similar} frames")
        if skipped_interval > 0:
            print(f"  ❌ Quá gần về thời gian: {skipped_interval} frames")
        print(f"\n💡 Tips:")
        print(f"  • Muốn lưu nhiều frame hơn → Giảm blur_thresh (hiện tại: {blur_threshold:.0f})")
        print(f"  • Muốn lọc frame trùng chặt hơn → Tăng similarity_thresh (hiện tại: {similarity_threshold:.2f})")
        print(f"  • Muốn lọc frame trùng lỏng hơn → Giảm similarity_thresh")


def main():
    parser = argparse.ArgumentParser(description="Tách video thành nhiều frame (lọc mờ + lọc trùng)")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn video. Mặc định: video mới nhất trong recordings/")
    parser.add_argument("--out", type=str, default=None, help="Thư mục lưu frames. Mặc định: recordings/frames_<video>_<timestamp>/")
    parser.add_argument("--every", type=int, default=1, help="Lưu mỗi N frame (mặc định: 1 = mọi frame)")
    parser.add_argument("--min-interval", type=float, default=0.0, help="Khoảng thời gian tối thiểu (giây) giữa các frame đã lưu")
    parser.add_argument("--blur-thresh", type=float, default=100.0, help="Ngưỡng lọc mờ (Laplacian variance). Chỉ lưu frame sắc nét >= threshold (mặc định: 100)")
    parser.add_argument("--similarity-thresh", type=float, default=0.85, help="Ngưỡng similarity (0-1). Frame có similarity >= threshold sẽ bị bỏ qua (mặc định: 0.85)")
    args = parser.parse_args()

    video_path = args.video
    if video_path is None:
        video_path = find_latest_video("recordings")
        if video_path is None:
            print("Không tìm thấy video trong thư mục recordings/. Hãy truyền --video.")
            return
        print(f"Tự động chọn video mới nhất: {video_path}")

    if not os.path.isfile(video_path):
        print(f"Không tồn tại file video: {video_path}")
        return

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.out or os.path.join("recordings", f"frames_{base_name}_{timestamp}")

    if args.every < 1:
        print("--every phải >= 1")
        return

    extract_frames(
        video_path,
        output_dir,
        every=args.every,
        min_interval_sec=args.min_interval,
        blur_threshold=args.blur_thresh,
        similarity_threshold=args.similarity_thresh,
    )


if __name__ == "__main__":
    main()


