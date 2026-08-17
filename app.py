import streamlit as st
import pickle, torch, numpy as np
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms

st.set_page_config(page_title="Image Classifier", page_icon="🖼️", layout="wide")

# --- css ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0a0a23, #1a1a3e, #0d0d2b); }
    .main-title {
        font-family: 'Inter', sans-serif; font-size: 2.8rem; font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.3rem;
    }
    .subtitle {
        font-family: 'Inter', sans-serif; font-size: 1rem; color: #a0a0c0;
        text-align: center; margin-bottom: 1.5rem;
    }
    .result-box {
        padding: 1.5rem; border-radius: 16px; text-align: center; margin-top: 1rem;
        background: linear-gradient(135deg, rgba(123,47,247,0.15), rgba(0,210,255,0.05));
        border: 2px solid rgba(123,47,247,0.4);
    }
    .result-class {
        font-family: 'Inter', sans-serif; font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-transform: capitalize;
    }
    .conf-text { font-size: 1rem; color: #a0a0c0; margin-top: 0.5rem; }
    .conf-bar { height: 10px; border-radius: 5px; background: rgba(255,255,255,0.1); margin-top: 0.8rem; overflow: hidden; }
    .conf-fill { height: 100%; background: linear-gradient(90deg, #7b2ff7, #00d2ff); border-radius: 5px; }
    .stat-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .stat-value { font-size: 1.3rem; font-weight: 700; color: #00d2ff; }
    .stat-label { font-size: 0.8rem; color: #a0a0c0; margin-top: 0.2rem; }
    div.stButton > button {
        background: linear-gradient(90deg, #7b2ff7, #00d2ff); color: white;
        border: none; border-radius: 12px; padding: 0.7rem 2rem;
        font-weight: 600; font-size: 1rem; width: 100%; transition: all 0.3s;
    }
    div.stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(123,47,247,0.4);
    }
    footer { display: none; } #MainMenu { display: none; }
</style>
""", unsafe_allow_html=True)

# --- model ---
class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.3)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 4 * 4)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

model = ImageCNN()
model.load_state_dict(torch.load('image_model.pth', map_location=torch.device('cpu')))
model.eval()

with open('classes.pkl', 'rb') as f:
    classes = pickle.load(f)

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

def predict(image):
    img = Image.open(image).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, pred = torch.max(probs, 1)
    return classes[pred.item()], conf.item() * 100

# --- ui ---
st.markdown('<p class="main-title">Image Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">CNN &mdash; PyTorch &mdash; CIFAR-10</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
    if uploaded:
        st.image(uploaded, use_container_width=True)

with col2:
    if uploaded:
        if st.button('Classify'):
            with st.spinner('Analyzing...'):
                label, conf = predict(uploaded)

                st.markdown(f'''
                <div class="result-box">
                    <div class="result-class">{label}</div>
                    <div class="conf-bar"><div class="conf-fill" style="width:{conf}%"></div></div>
                    <div class="conf-text">Confidence: {conf:.1f}%</div>
                </div>
                ''', unsafe_allow_html=True)

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f'<div class="stat-card"><div class="stat-value">{conf:.1f}%</div><div class="stat-label">Confidence</div></div>', unsafe_allow_html=True)
                with mc2:
                    st.markdown('<div class="stat-card"><div class="stat-value">CNN</div><div class="stat-label">Model</div></div>', unsafe_allow_html=True)
                with mc3:
                    st.markdown('<div class="stat-card"><div class="stat-value">CIFAR-10</div><div class="stat-label">Dataset</div></div>', unsafe_allow_html=True)
    else:
        st.info('Upload an image to classify')

# supported classes
st.markdown("""
<div style="text-align:center; margin-top:2rem;">
    <span style="color:#a0a0c0; font-size:0.9rem;">Supported classes: </span>
    <span style="color:#7b2ff7; font-size:0.9rem;">✈️ airplane · 🚗 automobile · 🐦 bird · 🐱 cat · 🦌 deer · 🐕 dog · 🐸 frog · 🐴 horse · 🚢 ship · 🚛 truck</span>
</div>
""", unsafe_allow_html=True)