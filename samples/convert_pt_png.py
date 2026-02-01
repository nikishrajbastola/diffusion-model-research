import torch
import matplotlib.pyplot as plt
import os
import numpy as np
from PIL import Image

input_folder = r"F:\Research_stuff\samples"
output_folder = r"F:\Research_stuff\samples\images_fixed"

os.makedirs(output_folder, exist_ok=True)

def normalize(img):
    img = img - img.min()
    if img.max() != 0:
        img = img / img.max()
    return img

def upscale(img, size=256):
    pil_img = Image.fromarray((img * 255).astype(np.uint8))
    pil_img = pil_img.resize((size, size), Image.NEAREST)
    return pil_img

def convert(file_name):
    pt_path = os.path.join(input_folder, file_name)
    tensor = torch.load(pt_path)

    # FIX: Remove ALL size-1 dimensions → becomes (28, 28)
    tensor = tensor.squeeze()

    img = tensor.detach().cpu().numpy()
    img = normalize(img)
    upscale_img = upscale(img)

    out_path = os.path.join(output_folder, file_name.replace(".pt", "_fixed.png"))
    upscale_img.save(out_path)
    print(f"Saved enhanced PNG: {out_path}")

convert("epoch_1.pt")
convert("epoch_2.pt")
