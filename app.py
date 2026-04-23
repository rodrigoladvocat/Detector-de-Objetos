try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import io
import os
import streamlit as st
import pandas as pd
from PIL import Image

from utils.detector import load_model, detect_objects, draw_detections, get_summary, count_objects
from utils.analyzer import create_client, analyze_scene

st.set_page_config(
    page_title="Detector de Objetos — YOLOv8 + Gemini",
    page_icon="🔍",
    layout="wide",
)


def _get_api_key() -> str:
    # st.secrets raises if no secrets.toml is configured — treat as "not set"
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


GEMINI_API_KEY = _get_api_key()

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configurações")

    st.subheader("🤖 Análise com IA")
    ai_configured = bool(GEMINI_API_KEY)
    enable_ai = st.toggle(
        "Ativar análise por IA",
        value=ai_configured,
        disabled=not ai_configured,
        help=(
            "O Gemini descreve a cena detectada."
            if ai_configured
            else "API key não configurada — análise indisponível."
        ),
    )
    if ai_configured:
        st.caption("✅ Gemini configurado")
    else:
        st.caption("⚠️ Gemini não configurado")

    st.divider()
    st.subheader("🔍 Detecção")

    confidence = st.slider(
        "Confiança mínima",
        min_value=0.0, max_value=1.0, value=0.25, step=0.05,
        help="Detecções com confiança abaixo deste valor são descartadas.",
    )

    model_name = st.selectbox(
        "Modelo",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        index=0,
        format_func=lambda x: {
            "yolov8n.pt": "yolov8n (rápido)",
            "yolov8s.pt": "yolov8s (balanceado)",
            "yolov8m.pt": "yolov8m (preciso)",
        }[x],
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

st.title("🔍 Detector de Objetos + Análise de Cena")
st.markdown(
    "Faça upload (ou tire uma foto) de uma imagem. O **YOLOv8** identifica os objetos "
    "e o **Gemini** descreve a cena como um humano descreveria."
)

tab_upload, tab_camera = st.tabs(["📁 Upload de arquivo", "📷 Tirar foto"])

with tab_upload:
    uploaded = st.file_uploader(
        "Escolha uma imagem",
        type=["jpg", "jpeg", "png", "webp"],
        help="Tamanho máximo: 10 MB",
    )

with tab_camera:
    snapshot = st.camera_input("Câmera")

source = uploaded or snapshot

if source is None:
    st.info("📂 Aguardando imagem — faça upload ou use a câmera.")
    st.stop()

# Carregar imagem
try:
    image = Image.open(source)
    image.verify()
    image = Image.open(source)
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

# ── Análise com Gemini ─────────────────────────────────────────────────────────

st.divider()
st.subheader("🤖 Análise da cena (Gemini)")

if not GEMINI_API_KEY:
    st.info(
        "💡 Análise por IA indisponível — `GEMINI_API_KEY` não configurada. "
        "Defina em `.streamlit/secrets.toml` (local) ou nos Secrets do deploy para ativar."
    )
elif not enable_ai:
    st.caption("Análise por IA desativada na barra lateral.")
else:
    with st.spinner("Analisando cena…"):
        try:
            client = create_client(GEMINI_API_KEY)
            analysis = analyze_scene(client, summary)
            st.markdown(analysis)
        except Exception as e:
            msg = str(e).lower()
            if "api key" in msg or "api_key" in msg or "unauthenticated" in msg or "permission" in msg:
                st.warning(
                    "⚠️ API key inválida ou sem permissão. Verifique a chave em "
                    "[aistudio.google.com/apikey](https://aistudio.google.com/apikey)."
                )
            elif "quota" in msg or "rate" in msg or "resource_exhausted" in msg:
                st.warning("⚠️ Limite de requisições atingido. Tente novamente em alguns instantes.")
            else:
                st.warning(f"⚠️ Não foi possível analisar a cena: {e}")

            print("Erro durante análise com Gemini: ", e)
# ── Download ───────────────────────────────────────────────────────────────────

st.divider()

buf = io.BytesIO()
Image.fromarray(annotated).save(buf, format="PNG")
st.download_button(
    label="⬇️ Baixar imagem com detecções",
    data=buf.getvalue(),
    file_name="deteccoes.png",
    mime="image/png",
)
