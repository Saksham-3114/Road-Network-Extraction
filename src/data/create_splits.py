import os, random, pathlib

random.seed(42)
img_dir = pathlib.Path("dataset/tiles/images")
all_imgs = sorted(os.listdir(img_dir))
random.shuffle(all_imgs)

n = len(all_imgs)
train, val, test = all_imgs[:int(0.8*n)], all_imgs[int(0.8*n):int(0.9*n)], all_imgs[int(0.9*n):]

os.makedirs("dataset/splits", exist_ok=True)
open("dataset/splits/train.txt", "w").write("\n".join(train))
open("dataset/splits/val.txt", "w").write("\n".join(val))
open("dataset/splits/test.txt", "w").write("\n".join(test))

print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
