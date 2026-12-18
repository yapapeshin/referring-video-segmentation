import os, random
import numpy as np
import torch
from PIL import Image

SEED = 42
DAVIS_ROOT = "data/DAVIS"
IMG_DIR = os.path.join(DAVIS_ROOT, "JPEGImages", "480p")
ANN_DIR = os.path.join(DAVIS_ROOT, "Annotations", "480p")

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_frames(video):
    d = os.path.join(IMG_DIR, video)
    files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
    return [os.path.join(d, f) for f in files]

def load_gt(video, obj_id):
    d = os.path.join(ANN_DIR, video)
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    masks = []
    for f in files:
        ann = np.array(Image.open(os.path.join(d, f)))  # palette PNG: id объекта
        masks.append(ann == obj_id)
    return np.stack(masks)