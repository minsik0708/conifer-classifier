import random, shutil
from pathlib import Path

random.seed(42)
train = Path("data/train")
val = Path("data/val")

for sp in train.iterdir():
    if not sp.is_dir():
        continue
    files = [f for f in sp.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    random.shuffle(files)
    n_val = max(1, int(len(files) * 0.2))
    (val / sp.name).mkdir(parents=True, exist_ok=True)
    for f in files[:n_val]:
        shutil.move(str(f), str(val / sp.name / f.name))
    print(sp.name, "train", len(files) - n_val, "val", n_val)
