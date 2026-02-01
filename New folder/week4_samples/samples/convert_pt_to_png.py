import torch
import os
from torchvision.utils import save_image

# Paths
PT_DIR = "."               # current folder
OUT_DIR = "png"

os.makedirs(OUT_DIR, exist_ok=True)

for fname in os.listdir(PT_DIR):
    if fname.endswith(".pt"):
        path = os.path.join(PT_DIR, fname)
        imgs = torch.load(path, map_location="cpu")

        # imgs shape: (N, 1, 28, 28)
        imgs = imgs.clamp(0, 1)

        out_path = os.path.join(OUT_DIR, fname.replace(".pt", ".png"))
        save_image(imgs, out_path, nrow=8)

        print(f"Saved {out_path}")
