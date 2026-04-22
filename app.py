import io
import streamlit as st
import pandas as pd
from PIL import Image

from utils.detector import load_model, detect_objects, draw_detections, get_summary, count_objects

st.set_page_config(
    page_title="Detector de Objetos — YOLOv8",
    page_icon="🔍",
    layout="wide",
)

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configurações")

    confidence = st.slider(
        "Confiança mínima",
        min_value=0.0, max_value=1.0, value=0.25, step=0.05,
        help="Detecções com confiança abaixo deste valor são descartadas.",
    )

    model_name = st.selectbox(
        "Modelo",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        index=0,
        help="Nano → mais rápido | Medium → mais preciso",
    )

    st.divider()
    st.markdown("**80 classes detectáveis (COCO)**")
    coco_classes = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]
    st.caption(", ".join(coco_classes))

# ── Carregar modelo (cacheado) ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Carregando modelo YOLOv8…")
def get_model(name: str):
    return load_model(name)

model = get_model(model_name)

# ── Interface principal ────────────────────────────────────────────────────────

st.title("🔍 Detector de Objetos em Tempo Real")
st.markdown(
    "Faça upload de uma imagem e o modelo **YOLOv8** identificará automaticamente "
    "os objetos presentes, desenhando bounding boxes com nome e confiança."
)

uploaded = st.file_uploader(
    "Escolha uma imagem",
    type=["jpg", "jpeg", "png", "webp"],
    help="Tamanho máximo: 10 MB",
)

if uploaded is None:
    st.info("📂 Aguardando upload de imagem…")
    st.stop()

# Carregar imagem
try:
    image = Image.open(uploaded)
    image.verify()          # detecta arquivos corrompidos
    image = Image.open(uploaded)   # reabrir após verify()
except Exception:
    st.error("❌ Não foi possível abrir a imagem. Verifique se o arquivo não está corrompido.")
    st.stop()

col_orig, col_detect = st.columns(2)

with col_orig:
    st.subheader("Imagem original")
    st.image(image, use_container_width=True)

# Rodar detecção
with st.spinner("Detectando objetos…"):
    try:
        results = detect_objects(model, image, confidence_threshold=confidence)
        annotated = draw_detections(image, results)
        summary = get_summary(results)
        counts = count_objects(results)
    except Exception as e:
        st.error(f"❌ Erro durante a detecção: {e}")
        st.stop()

with col_detect:
    st.subheader("Objetos detectados")
    st.image(annotated, use_container_width=True)

# ── Resultados ─────────────────────────────────────────────────────────────────

if not summary:
    st.warning(
        "Nenhum objeto detectado com o threshold atual. "
        "Tente reduzir a **confiança mínima** na barra lateral."
    )
    st.stop()

st.divider()

col_table, col_count = st.columns([3, 2])

with col_table:
    st.subheader(f"📋 Detecções ({len(summary)} total)")
    df = pd.DataFrame(summary)
    st.dataframe(df, use_container_width=True, hide_index=True)

with col_count:
    st.subheader("📊 Contagem por categoria")
    for obj, n in counts.items():
        st.metric(label=obj, value=n)

# ── Download ───────────────────────────────────────────────────────────────────

buf = io.BytesIO()
Image.fromarray(annotated).save(buf, format="PNG")
st.download_button(
    label="⬇️ Baixar imagem com detecções",
    data=buf.getvalue(),
    file_name="deteccoes.png",
    mime="image/png",
)
