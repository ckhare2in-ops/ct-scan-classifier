"""Demo app: streamlit run app.py (needs model.pt from the notebook next to this file)."""
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import mobilenet_v3_large

MODEL = Path(__file__).with_name("model.pt")
MEANING = {
    "nCT": "No COVID-19 pneumonia features found",
    "pCT": "Features of COVID-19 pneumonia found",
    "NiCT": "Too little lung visible to judge",
}


@st.cache_resource
def load():
    ck = torch.load(MODEL, map_location="cpu", weights_only=True)
    net = mobilenet_v3_large(weights=None)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(ck["classes"]))
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck


def analyse(net, ck, image):
    """Return class probabilities, the slice, and a Grad-CAM overlay for the pCT class."""
    gray = np.asarray(image.convert("L").resize((ck["store"], ck["store"]), Image.BILINEAR))
    x = torch.from_numpy(gray.copy()).float().div(255)[None, None]
    x = F.interpolate(x, size=(ck["size"], ck["size"]), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    fmap = net.features((x.expand(-1, 3, -1, -1) - mean) / std).detach().requires_grad_(True)
    logits = net.classifier(torch.flatten(net.avgpool(fmap), 1))
    grad, = torch.autograd.grad(logits[0, ck["classes"].index("pCT")], fmap)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=gray.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    base = np.repeat(gray[..., None] / 255, 3, axis=2)
    overlay = 0.6 * base + 0.4 * matplotlib.colormaps["jet"](cam)[..., :3]
    return logits.detach().softmax(1)[0].numpy(), gray, overlay


st.set_page_config(page_title="CT slice classifier", page_icon="🫁")
st.title("Chest CT slice classifier")
st.warning("Educational demo. Not a medical device: do not use it to make health decisions.")

if not MODEL.exists():
    st.error("model.pt not found. Run the notebook, then put its model.pt next to app.py.")
    st.stop()

net, ck = load()
file = st.file_uploader("Upload one axial chest CT slice", type=["jpg", "jpeg", "png"])
if file:
    probs, gray, overlay = analyse(net, ck, Image.open(file))
    p_pos = float(probs[ck["classes"].index("pCT")])
    top = ck["classes"][int(probs.argmax())]
    if p_pos >= ck["threshold"]:
        st.subheader("Flagged for review")
        st.write(f"The pCT score of {p_pos:.1%} is at or above the screening cut-off of {ck['threshold']:.1%}. "
                 "The cut-off is set to miss few positives, so a slice can be flagged even when pCT is not the top class.")
    else:
        st.subheader("Not flagged")
    st.write(f"Most likely class: **{top}**. {MEANING[top]}.")
    left, right = st.columns(2)
    left.image(gray, caption="Slice")
    right.image(overlay, caption="What pushed the pCT score (Grad-CAM)", clamp=True)
    for name, p in zip(ck["classes"], probs):
        st.progress(float(p), text=f"{name}: {p:.1%}")
    st.caption("The model always picks one of its three classes, even for an image that is not a CT scan.")
