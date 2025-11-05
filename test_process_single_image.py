"""
Test Process Single Image
=========================
Test process_extracted_frames.py trên 1 ảnh đơn lẻ

Usage:
    python test_process_single_image.py --image 1.jpg
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path

# Import process_extracted_frames
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.process_extracted_frames import find_latest_frames_dir, main as process_main
import argparse


def process_single_image(image_path: str, output_dir: str = None):
    """
    Process một ảnh đơn lẻ bằng process_extracted_frames.py
    
    Args:
        image_path: Đường dẫn đến ảnh
        output_dir: Thư mục output (mặc định: test_single_output/)
    """
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Tạo thư mục tạm cho frames
    temp_frames_dir = tempfile.mkdtemp(prefix="test_frame_", dir=".")
    print(f"📁 Created temp frames directory: {temp_frames_dir}")
    
    try:
        # Copy ảnh vào thư mục frames
        image_name = os.path.basename(image_path)
        dest_path = os.path.join(temp_frames_dir, image_name)
        shutil.copy2(image_path, dest_path)
        print(f"✅ Copied image to: {dest_path}")
        
        # Set output directory
        if output_dir is None:
            output_dir = "test_single_output"
        
        # Chạy process_extracted_frames với thư mục tạm
        print(f"\n🚀 Starting processing...")
        print(f"   Input: {temp_frames_dir}")
        print(f"   Output: {output_dir}\n")
        print("="*70)
        
        # Override sys.argv để simulate command line arguments
        original_argv = sys.argv.copy()
        sys.argv = [
            "process_extracted_frames.py",
            "--input-dir", temp_frames_dir,
            "--out", output_dir
        ]
        
        try:
            process_main()
        finally:
            sys.argv = original_argv
        
        print("="*70)
        
        # Check output
        if os.path.exists(output_dir):
            step8_files = list(Path(output_dir).glob("*_8.jpg"))
            step7_files = list(Path(output_dir).glob("*_7.jpg"))
            
            if step8_files:
                print(f"\n✅ SUCCESS! Output files:")
                print(f"   📄 Step 8 (HYBRID): {step8_files[0]}")
                if step7_files:
                    print(f"   📄 Step 7 (Hole): {step7_files[0]}")
                print(f"\n📂 Full output directory: {output_dir}")
                print(f"\n💡 Tips:")
                print(f"   - Open Step 8 file to see hybrid approach result")
                print(f"   - Compare with Step 7 to see difference")
            else:
                print(f"\n⚠️  No Step 8 files found in {output_dir}")
                all_files = list(Path(output_dir).glob("*_*.jpg"))
                if all_files:
                    print(f"   Found {len(all_files)} files:")
                    for f in sorted(all_files)[:5]:
                        print(f"     {f.name}")
        else:
            print(f"\n❌ Output directory not created: {output_dir}")
    
    finally:
        # Cleanup temp directory (optional - có thể giữ để debug)
        print(f"\n📁 Temp frames directory: {temp_frames_dir}")
        print(f"   (You can delete it manually if needed)")


def main():
    parser = argparse.ArgumentParser(description="Test process_extracted_frames.py on single image")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default: test_single_output/)")
    args = parser.parse_args()
    
    process_single_image(args.image, args.output)


if __name__ == "__main__":
    main()

