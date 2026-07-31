import numpy as np
import cv2
from pathlib import Path
import random

def generate_calibration_data(num_samples=100):
    """从数据集中抽取图片生成校准数据"""
    
    print(f"Generating {num_samples} calibration samples...")
    
    # 查找图片目录
    image_dirs = [
        Path("/proj57_code/output/dataset/videos/observation.images.fpv/chunk-000"),
        Path("/proj57_code/output/dataset/videos/observation.images.fpv/chunk-000"),
    ]
    
    image_dir = None
    for d in image_dirs:
        if d.exists():
            image_dir = d
            break
    
    images = []
    
    if image_dir:
        jpg_files = list(image_dir.glob("*.jpg"))
        print(f"Found {len(jpg_files)} images in {image_dir}")
        random.shuffle(jpg_files)
        
        count = 0
        for img_path in jpg_files:
            if count >= num_samples:
                break
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                img = img.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                img = (img - mean) / std
                img = img.transpose(2, 0, 1)
                images.append(img)
                count += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
    
    # 如果图片不够，用随机数据补充
    while len(images) < num_samples:
        img = np.random.randn(3, 224, 224).astype(np.float32)
        images.append(img)
    
    calib_data = np.stack(images[:num_samples])
    
    output_path = "/workspace/calibration/calibration_data.npz"
    Path("/workspace/calibration").mkdir(exist_ok=True)
    np.savez(output_path, image=calib_data)
    print(f"✅ Calibration data saved: {output_path}")
    print(f"   Shape: {calib_data.shape}")

if __name__ == "__main__":
    generate_calibration_data(100)