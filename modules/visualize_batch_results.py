import os
import glob
import argparse
import cv2


def slide_folder(folder: str, pattern: str = "*_7.jpg") -> None:
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        print(f"No files matching pattern '{pattern}' in {folder}")
        return

    idx = 0
    total = len(files)
    print("Controls: n=next, p=prev, s=save copy, q=quit")

    while True:
        path = files[idx]
        img = cv2.imread(path)
        if img is None:
            print(f"Cannot read: {path}")
            # try next
            idx = (idx + 1) % total
            continue

        view = img.copy()
        info = f"{os.path.basename(path)}  [{idx+1}/{total}]  (n/p to navigate, q to quit)"
        cv2.putText(view, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(view, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Processed Batch Viewer", view)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('n'):
            idx = (idx + 1) % total
        elif key == ord('p'):
            idx = (idx - 1 + total) % total
        elif key == ord('s'):
            out = os.path.join(folder, f"preview_{idx+1:04d}.jpg")
            cv2.imwrite(out, view)
            print(f"Saved: {out}")

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="View processed batch results (step7) as a slideshow")
    parser.add_argument("--batch-dir", type=str, required=True, help="Path to final_results/batch_* directory")
    parser.add_argument("--pattern", type=str, default="*_7.jpg", help="Glob pattern to view (e.g., *_4.jpg, *_5.jpg, *_7.jpg)")
    args = parser.parse_args()

    if not os.path.isdir(args.batch_dir):
        print(f"Directory not found: {args.batch_dir}")
        return

    slide_folder(args.batch_dir, args.pattern)


if __name__ == "__main__":
    main()


