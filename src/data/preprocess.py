import os
import cv2
from tqdm import tqdm
from pathlib import Path

# ---------- helper: tile one image ----------
def tile_image(img_path, mask_path, out_img_dir, out_mask_dir, tile_size=512, stride=256):
    img = cv2.imread(str(img_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    h, w = mask.shape
    base_name = img_path.stem.replace("_sat", "")

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    tile_id = 0
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            img_crop = img[y:y+tile_size, x:x+tile_size]
            mask_crop = mask[y:y+tile_size, x:x+tile_size]

            img_name = f"{base_name}_{tile_id:04d}.jpg"
            mask_name = f"{base_name}_{tile_id:04d}.png"

            cv2.imwrite(os.path.join(out_img_dir, img_name), img_crop)
            cv2.imwrite(os.path.join(out_mask_dir, mask_name), mask_crop)
            tile_id += 1
    return tile_id


# ---------- main preprocessing ----------
def preprocess_split(split_dir, out_img_dir, out_mask_dir, tile_size=512, stride=256):
    split_path = Path(split_dir)
    img_files = sorted(split_path.glob("*_sat.jpg"))
    total_tiles = 0
    for img_path in tqdm(img_files, desc=f"Tiling {split_dir}"):
        mask_path = img_path.with_name(img_path.name.replace("_sat.jpg", "_mask.png"))
        if mask_path.exists():
            total_tiles += tile_image(img_path, mask_path, out_img_dir, out_mask_dir, tile_size, stride)
    print(f"Total tiles created for {split_dir}: {total_tiles}")


def main():
    # output directories
    out_img_dir = Path("dataset/tiles/images")
    out_mask_dir = Path("dataset/tiles/masks")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    # preprocess each split
    preprocess_split("dataset/raw/train", out_img_dir, out_mask_dir)
    # preprocess_split("data/raw/valid", out_img_dir, out_mask_dir)
    # note: test split has no masks, skip for now


if __name__ == "__main__":
    main()
