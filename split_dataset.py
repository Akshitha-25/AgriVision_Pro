import os
import shutil
import random

# Source path where raw files live
source_dir = r"C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\agri_data\data"
# Destination dataset directory
target_dir = r"C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\dataset"

train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(target_dir, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, split, 'labels'), exist_ok=True)

image_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
images = [f for f in os.listdir(source_dir) if f.endswith(image_extensions)]

random.seed(42)
random.shuffle(images)

total_images = len(images)
train_end = int(total_images * train_ratio)
val_end = train_end + int(total_images * val_ratio)

splits = {
    'train': images[:train_end],
    'val': images[train_end:val_end],
    'test': images[val_end:]
}

for split_name, img_list in splits.items():
    for img_name in img_list:
        base_name = os.path.splitext(img_name)[0]
        label_name = base_name + '.txt'

        src_img_path = os.path.join(source_dir, img_name)
        src_lbl_path = os.path.join(source_dir, label_name)

        dst_img_path = os.path.join(target_dir, split_name, 'images', img_name)
        dst_lbl_path = os.path.join(target_dir, split_name, 'labels', label_name)

        shutil.copy(src_img_path, dst_img_path)

        if os.path.exists(src_lbl_path):
            shutil.copy(src_lbl_path, dst_lbl_path)

print(f"Dataset successfully created at {target_dir}")