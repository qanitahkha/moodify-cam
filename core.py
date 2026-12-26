"""Fungsi inti Moodify Cam: deteksi wajah, CLAHE, inferensi (TTA), dan Grad-CAM."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from approach.ResEmoteNet import ResEmoteNet

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ResEmoteNet().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt.get("classes", CLASSES)


def detect_and_crop_face(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
    if len(faces) == 0:
        return rgb, False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad = int(0.08 * max(w, h))
    return rgb[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad], True


def luminance(rgb):
    return float(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].mean())


def apply_clahe(rgb, clip_limit=2.5):
    y, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    y = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(y)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2RGB)


def predict(model, device, rgb):
    """Probabilitas rata-rata gambar asli dan cerminannya (test-time augmentation)."""
    x = EVAL_TF(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(torch.cat([x, torch.flip(x, dims=[3])]))
    return F.softmax(logits, dim=1).mean(0).cpu().numpy()


def gradcam(model, device, rgb, class_idx):
    x = EVAL_TF(Image.fromarray(rgb)).unsqueeze(0).to(device)
    store = {}

    def hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.update(grad=g))

    handle = model.conv3.register_forward_hook(hook)
    try:
        model.zero_grad()
        model(x)[0, class_idx].backward()
    finally:
        handle.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = (weights * store["act"]).sum(1).squeeze().clamp(min=0).detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip(0.42 * heat + 0.58 * rgb, 0, 255))
