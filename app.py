"""
Streamlit app - Step 1 (Neural-only baseline) demo
====================================================
Draw two digits, the CNN classifies each one independently, then we
add the two predicted labels together in plain Python (the "naive"
pipeline from step1_baseline.py).

Run locally:
    streamlit run app.py

Deploy for free (recommended path for a PyTorch app - Netlify can't
run Python/PyTorch, so use Streamlit Community Cloud instead):
    1. Push this folder to a public GitHub repo (include app.py,
       digit_cnn_baseline.pt, and requirements.txt)
    2. Go to https://share.streamlit.io -> "New app"
    3. Point it at your repo/branch/app.py -> Deploy
    That's it - free hosting, no server management.
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from streamlit_drawable_canvas import st_canvas
from PIL import Image

DEVICE = torch.device("cpu")  # deployment target - keep CPU-only for portability


# ---------------------------------------------------------------------
# Same model architecture as step1_baseline.py (must match saved weights)
# ---------------------------------------------------------------------
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@st.cache_resource
def load_model():
    model = DigitCNN()
    model.load_state_dict(torch.load("digit_cnn_baseline.pt", map_location=DEVICE))
    model.eval()
    return model


def canvas_to_model_input(canvas_image_data):
    """
    Convert a 280x280 RGBA canvas drawing into the 1x1x8x8 tensor format
    the model expects (matches sklearn's load_digits: 8x8, values 0-1
    after normalizing from a 0-16 grayscale range).
    """
    if canvas_image_data is None:
        return None

    img = Image.fromarray(canvas_image_data.astype(np.uint8), mode="RGBA").convert("L")
    img = img.resize((8, 8), Image.LANCZOS)  # downsample to match training data resolution
    arr = np.array(img).astype(np.float32)

    if arr.max() == 0:  # nothing drawn yet
        return None

    arr = (arr / arr.max()) * 16.0  # rescale to sklearn digits' 0-16 range
    arr = arr / 16.0  # normalize to [0, 1], same as DigitsDataset does
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, 8, 8)
    return tensor


def predict_digit(model, tensor):
    if tensor is None:
        return None, None
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred = int(probs.argmax().item())
    return pred, probs.numpy()


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.set_page_config(page_title="Neurosymbolic Digit Addition", page_icon="🔢", layout="centered")

st.title("Neurosymbolic Digit Addition - Step 1")
st.caption(
    "Neural-only baseline: a CNN classifies each digit independently, "
    "then we add the two predicted labels in plain Python. "
    "No uncertainty propagation, no joint training - this is the 'naive' pipeline."
)

model = load_model()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Digit A")
    canvas_a = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas_a",
    )

with col2:
    st.subheader("Digit B")
    canvas_b = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas_b",
    )

st.divider()

if st.button("Predict sum", type="primary", use_container_width=True):
    tensor_a = canvas_to_model_input(canvas_a.image_data) if canvas_a.image_data is not None else None
    tensor_b = canvas_to_model_input(canvas_b.image_data) if canvas_b.image_data is not None else None

    pred_a, probs_a = predict_digit(model, tensor_a)
    pred_b, probs_b = predict_digit(model, tensor_b)

    if pred_a is None or pred_b is None:
        st.warning("Please draw a digit in both boxes first.")
    else:
        pred_sum = pred_a + pred_b

        r1, r2, r3 = st.columns(3)
        r1.metric("Digit A prediction", pred_a)
        r2.metric("Digit B prediction", pred_b)
        r3.metric("Naive sum", pred_sum)

        with st.expander("See confidence per digit (this is what Step 2 will use instead of argmax)"):
            st.write("**Digit A** probabilities:", {i: round(float(p), 3) for i, p in enumerate(probs_a)})
            st.write("**Digit B** probabilities:", {i: round(float(p), 3) for i, p in enumerate(probs_b)})
            st.caption(
                "Right now we only use the single most likely digit (argmax) for each box, "
                "and throw away this uncertainty info before adding. That's exactly the gap "
                "Step 2 (probabilistic sum) is designed to close."
            )

st.divider()
st.caption(
    "Note: this model was trained on scikit-learn's low-resolution 8x8 digit dataset "
    "(not full MNIST, since MNIST's servers were unreachable in the training sandbox). "
    "Draw digits large and centered, similar to simple block handwriting, for best results - "
    "very stylized or off-center strokes may confuse the model since it saw fairly clean, "
    "centered digits during training."
)
