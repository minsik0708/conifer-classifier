import sys, torch, torch.nn as nn
from torchvision import transforms, models
from PIL import Image

ck = torch.load("conifer.pt", weights_only=False)
classes = ck["classes"]
model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model.load_state_dict(ck["model"])
model.eval()

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

img = tf(Image.open(sys.argv[1]).convert("RGB")).unsqueeze(0)
with torch.no_grad():
    probs = torch.softmax(model(img), 1)[0]
for p, c in sorted(zip(probs.tolist(), classes), reverse=True):
    print(f"{c}: {p*100:.1f}%")
