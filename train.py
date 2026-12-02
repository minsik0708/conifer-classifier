import torch, torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

dev = "cuda" if torch.cuda.is_available() else "cpu"
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

tr = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), norm])
va = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), norm])

train_ds = datasets.ImageFolder("data/train", tr)
val_ds = datasets.ImageFolder("data/val", va)
print("종 목록:", train_ds.classes)
tl = DataLoader(train_ds, batch_size=8, shuffle=True)
vl = DataLoader(val_ds, batch_size=8)

model = models.mobilenet_v2(weights="DEFAULT")
for p in model.features.parameters():
    p.requires_grad = False
model.classifier[1] = nn.Linear(model.last_channel, len(train_ds.classes))
model.to(dev)

opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for ep in range(15):
    model.train()
    for x, y in tl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    c = n = 0
    with torch.no_grad():
        for x, y in vl:
            x, y = x.to(dev), y.to(dev)
            c += (model(x).argmax(1) == y).sum().item()
            n += len(y)
    print(f"epoch {ep+1}  검증 정확도 {c/n:.3f}")

torch.save({"model": model.state_dict(), "classes": train_ds.classes}, "conifer.pt")
print("저장 완료: conifer.pt")
