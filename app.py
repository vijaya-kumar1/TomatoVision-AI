import os
import base64
from io import BytesIO
import urllib.request
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image, ImageOps


st.set_page_config(page_title="TomatoVision AI", page_icon="🍅", layout="wide")

st.markdown("""
<style>
    footer, #MainMenu { visibility: hidden; }

    .header { text-align: center; margin: 4px 0 22px; }
    .header h1 { font-size: 2.4rem; margin: 0; font-weight: 800; color: #ff3b30; }
    .header p { color: #9fb0bd; margin: 4px 0 0; }

    /* Uploaded image box */
    .leaf-box { width: 270px; }
    .leaf-box img {
        width: 270px; height: 270px; object-fit: cover;
        border-radius: 14px; display: block;
        box-shadow: 0 6px 18px rgba(0,0,0,.45);
    }
    .leaf-box .cap {
        text-align: center; color: #cfd8dc; font-size: 0.85rem;
        margin: 8px 0 12px; font-weight: 600;
    }

    /* Orange predict button */
    .stButton > button {
        background: linear-gradient(90deg, #ff5a1f, #ff3d00);
        color: #ffffff; border: none; border-radius: 10px;
        font-weight: 700; font-size: 16px; height: 48px; width: 270px;
    }
    .stButton > button:hover { background: #e64a19; color: #ffffff; }

    /* Result card */
    .result-card {
        background: #e8f3e8; border-radius: 16px; padding: 24px 28px;
        box-shadow: 0 6px 20px rgba(0,0,0,.35);
    }
    .result-card .name { font-size: 1.9rem; font-weight: 800; color: #1b5e20; }
    .result-card .name.bad { color: #b3261e; }
    .result-card .conf { font-size: 1.4rem; font-weight: 700; color: #1565c0; margin-top: 6px; }
    .result-card .remedy {
        margin-top: 14px; padding: 12px 14px; border-radius: 10px;
        background: #fff8e1; border-left: 5px solid #ffb300; color: #4e3b00;
    }
    .top3 { margin-top: 16px; }
    .top3 .row { color: #1b2a1b; font-weight: 600; margin-top: 10px; }
    .bar-bg { background: #c8dcc8; border-radius: 8px; height: 10px; margin-top: 4px; }
    .bar-fill { background: #2e7d32; height: 10px; border-radius: 8px; }

    .placeholder-card {
        background: #1f2933; border: 1px dashed #3b4a57; border-radius: 16px;
        padding: 40px 20px; text-align: center; color: #9fb0bd;
    }
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tomato_model_v4.keras")
MODEL_URL = "https://github.com/vijaya-kumar1/TomatoVision-AI/releases/download/v1/tomato_model_v4.keras"

CLASS_NAMES = [
    "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold",
    "Septoria_leaf_spot", "Spider_mites", "Target_Spot",
    "Yellow_Leaf_Curl_Virus", "Mosaic_virus", "healthy",
]

REMEDY = {
    "healthy": "✅ Great! Leaf is healthy. Keep maintaining it!",
    "Yellow_Leaf_Curl_Virus": "⚠️ Virus detected! Remove affected leaves immediately and spray for whitefly.",
    "Bacterial_spot": "🦠 Use copper-based spray. Avoid splashing water on leaves.",
    "Late_blight": "☔ Caused by high moisture! Use fungicide and ensure good ventilation.",
    "Early_blight": "🍂 Starts from lower leaves! Cut and remove affected leaves.",
    "Leaf_Mold": "🍃 Improve air circulation and reduce humidity.",
    "Septoria_leaf_spot": "🍂 Remove infected leaves and avoid overhead watering.",
    "Spider_mites": "🕷️ Spray neem oil and keep leaves clean.",
    "Target_Spot": "🎯 Use fungicide and remove infected leaves.",
    "Mosaic_virus": "🦠 Remove infected plants to stop spread. Control aphids.",
}


@st.cache_resource
def load_trained_model():
    if not os.path.isfile(MODEL_PATH):
        tmp_path = MODEL_PATH + ".tmp"
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def image_to_b64(img, max_side=700):
    """Embed image directly in HTML (no Streamlit media server needed)."""
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()
def has_face(image):
    try:
        import cv2
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if cascade.empty():
            return False
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return len(faces) > 0
    except Exception:
        return False

def validate_leaf(image):
    if has_face(image):
        return False, "🚨 Human face detected!", "Please upload ONLY a tomato leaf image."
    a = np.array(image)
    r, g, b = (a[:, :, i].astype(int) for i in range(3))

    green = (g > r + 10) & (g > b + 10)
    green_pct = green.mean() * 100

    skin = (r > 95) & (g > 40) & (b > 20) & (r > g + 15) & (r > b + 15)
    if skin.mean() * 100 > 25 and green_pct < 10:
        return False, "🚨 Human photo detected!", "Please upload ONLY a leaf image."

    white_pct = ((r > 200) & (g > 200) & (b > 200)).mean() * 100
    if white_pct > 50:
        return False, "📄 Looks like a white paper / document!", f"White area: {white_pct:.1f}%. Upload a leaf photo."

    yellow = (r > 150) & (g > 150) & (b < 100)
    leaf_pct = (green | yellow).mean() * 100
    if leaf_pct < 8:
        return False, "🌿 This doesn't look like a leaf!", f"Leaf colour only {leaf_pct:.1f}%. Upload a tomato leaf photo."

    return True, "", ""


def predict(image):
    model = load_trained_model()
    size = int(model.input_shape[1])
    arr = np.asarray(image.resize((size, size)), dtype=np.float32)[None, ...]
    scores = model.predict(arr, verbose=0)[0]
    if not np.isclose(scores.sum(), 1.0, atol=1e-3):
        scores = tf.nn.softmax(scores).numpy()
    return scores



st.markdown(
    '<div class="header"><h1>🍅 TomatoVision AI</h1>'
    '<p>Detect tomato leaf disease 🤖</p></div>',
    unsafe_allow_html=True,
)


uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info(" Upload a leaf photo, result will appear here!")
    st.stop()

try:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except Exception as e:
    st.error(f"Could not read this image: {e}")
    st.stop()


left, right = st.columns([1, 1.5], gap="large")

with left:
    st.markdown(
        f'<div class="leaf-box">'
        f'<img src="data:image/jpeg;base64,{image_to_b64(image)}" alt="leaf"/>'
        f'<div class="cap">Uploaded Tomato Leaf</div></div>',
        unsafe_allow_html=True,
    )
    run = st.button("🎯 Predict Disease")

with right:
    if not run:
        st.markdown(
            '<div class="placeholder-card">Click <b>Predict Disease</b> to see the result</div>',
            unsafe_allow_html=True,
        )
    else:
        ok, title, detail = validate_leaf(image)
        if not ok:
            st.error(title)
            st.warning(detail)
            st.stop()

        try:
            with st.spinner("AI is analysing the leaf..."):
                scores = predict(image)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        idx = int(np.argmax(scores))
        name = CLASS_NAMES[idx]
        conf = float(scores[idx]) * 100
        if conf < 60:
            st.error("❌ This doesn't look like a clear tomato leaf!")
            st.warning(f"Model confidence is too low ({conf:.1f}%). Please upload a close-up leaf photo.")
            st.stop()
        healthy = name == "healthy"

        top3_html = ""
        for i in np.argsort(scores)[-3:][::-1]:
            p = float(scores[i]) * 100
            top3_html += (
                f'<div class="row">{CLASS_NAMES[i]} — {p:.1f}%'
                f'<div class="bar-bg"><div class="bar-fill" style="width:{p:.1f}%"></div></div></div>'
            )

        warn = ""
        if conf < 85:
            warn = '<div class="remedy" style="background:#ffebee;border-left-color:#e53935;color:#7f1d1d;">🤔 Low confidence! Try a clearer, closer leaf photo.</div>'

        st.markdown(
            f"""
            <div class="result-card">
                <div class="name {'' if healthy else 'bad'}">{'🌿' if healthy else '🦠'} {name}</div>
                <div class="conf">📊 {conf:.2f}%</div>
                <div class="remedy">{REMEDY.get(name, "Please consult an expert.")}</div>
                <div class="top3"><b style="color:#1b2a1b;">Top 3 possibilities</b>{top3_html}</div>
                {warn}
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")
st.caption("created by vijayakumar 📈🚀 TomatoVision AI")
