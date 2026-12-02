import streamlit as st
import torch, torch.nn as nn
from torchvision import transforms, models
from PIL import Image

NAMES = {"bijanamu": "비자나무", "cheukbaek": "측백나무", "gomsol": "곰솔",
         "gusang": "구상나무", "jatnamu": "잣나무", "jeonnamu": "전나무", "sonamu": "소나무"}

@st.cache_resource
def load():
    ck = torch.load("conifer.pt", weights_only=False)
    m = models.mobilenet_v2()
    m.classifier[1] = nn.Linear(m.last_channel, len(ck["classes"]))
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck["classes"]

model, classes = load()
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
     transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

st.title("침엽수 종 분류기")
f = st.file_uploader("이미지를 업로드하세요", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    st.image(img, width=350)
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0].tolist()
    res = sorted(zip(probs, classes), reverse=True)
    st.subheader(f"가장 가까운 종: {NAMES.get(res[0][1], res[0][1])} ({res[0][0]*100:.1f}%)")
    for p, c in res:
        st.write(f"{NAMES.get(c, c)}: {p*100:.1f}%")
        st.progress(p)
    st.caption("참고용입니다. 학습하지 않은 종도 억지로 분류할 수 있습니다.")
