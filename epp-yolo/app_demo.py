"""
app_demo.py — Interfaz web de demostración para EPP-YOLO
Coloca este archivo en la raíz del proyecto (junto a main.py) y ejecuta:
    streamlit run app_demo.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import streamlit as st

# ── Agrega el proyecto al path para importar src ──────────────────────────────
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

# ── Configuración de página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="EPP Vision · Demo",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Fondo oscuro industrial */
.stApp {
    background: #0d0f14;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #13161e !important;
    border-right: 1px solid #2a2d3a;
}

/* Título principal */
.titulo-demo {
    font-family: 'Space Mono', monospace;
    font-size: 2.1rem;
    font-weight: 700;
    letter-spacing: -1px;
    background: linear-gradient(90deg, #00e5ff, #00bfa5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.subtitulo-demo {
    font-size: 0.85rem;
    color: #6b7280;
    font-family: 'Space Mono', monospace;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 2px;
}

/* Tarjetas de métricas */
.metrica-card {
    background: #181b24;
    border: 1px solid #2a2d3a;
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
    transition: border-color 0.3s;
}

.metrica-card:hover { border-color: #00e5ff44; }

.metrica-valor {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    line-height: 1;
}

.metrica-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #6b7280;
    margin-top: 4px;
}

/* Badge de estado */
.badge-ok {
    display: inline-block;
    background: #00bfa522;
    color: #00e5b0;
    border: 1px solid #00bfa5;
    border-radius: 20px;
    padding: 3px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
}

.badge-alerta {
    display: inline-block;
    background: #ff4d4d22;
    color: #ff6b6b;
    border: 1px solid #ff4d4d;
    border-radius: 20px;
    padding: 3px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    animation: pulso 1s infinite;
}

@keyframes pulso {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.badge-inactivo {
    display: inline-block;
    background: #2a2d3a;
    color: #6b7280;
    border: 1px solid #3a3d4a;
    border-radius: 20px;
    padding: 3px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
}

/* Lista de trabajadores */
.trabajador-item {
    background: #181b24;
    border-left: 3px solid #00bfa5;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.85rem;
}

.trabajador-alerta {
    border-left-color: #ff4d4d;
}

/* Botón principal */
.stButton > button {
    background: linear-gradient(135deg, #00bfa5, #0097a7) !important;
    color: #0d0f14 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    letter-spacing: 1px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Video frame */
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid #2a2d3a;
}

/* Slider */
.stSlider [data-baseweb="slider"] { padding: 0 !important; }

/* Separador */
hr { border-color: #2a2d3a !important; }

/* Ocultar footer de Streamlit */
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def encontrar_modelo() -> str | None:
    candidatos = [
        "runs/detect/runs/detect/epp_train-2/weights/best.pt",
        "runs/detect/epp_train-2/weights/best.pt",
        "runs/detect/epp_train/weights/best.pt",
    ]
    for c in candidatos:
        if (RAIZ / c).exists():
            return str(RAIZ / c)
    # búsqueda automática
    for p in sorted(RAIZ.rglob("best.pt")):
        return str(p)
    return None


@st.cache_resource(show_spinner="Cargando modelo YOLO…")
def cargar_modelo(ruta: str):
    from ultralytics import YOLO
    return YOLO(ruta)


def nombres_visibles_local() -> dict:
    return {
        "person": "Trabajador",
        "helmet": "Casco ✅",
        "vest": "Chaleco ✅",
        "gloves": "Guantes ✅",
        "goggles": "Gafas ✅",
        "mask": "Mascarilla ✅",
        "safety_shoes": "Zapatos seg. ✅",
        "no_helmet": "Sin casco ⚠️",
        "no_vest": "Sin chaleco ⚠️",
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuración")
    st.markdown("---")

    modelo_auto = encontrar_modelo()
    if modelo_auto:
        st.success(f"Modelo encontrado:\n`{Path(modelo_auto).name}`")
        ruta_modelo = modelo_auto
    else:
        st.warning("No se encontró best.pt automáticamente.")
        ruta_modelo = st.text_input("Ruta al modelo (.pt)", placeholder="runs/detect/.../best.pt")

    st.markdown("---")
    fuente_camara = st.selectbox("📷 Cámara", options=["0 (principal)", "1", "2"], index=0)
    idx_cam = int(fuente_camara.split(" ")[0])

    confianza = st.slider("Umbral de confianza", 0.1, 0.95, 0.45, 0.05)
    saltar = st.slider("Saltar frames (velocidad)", 1, 5, 2)
    tamano = st.select_slider("Tamaño de inferencia", options=[320, 416, 512, 640], value=416)

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.72rem;color:#6b7280;font-family:Space Mono,monospace'>"
        "EPP-YOLO · Demo UI<br>Equipo de Percepción</div>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────────

col_titulo, col_badge = st.columns([3, 1])
with col_titulo:
    st.markdown('<div class="titulo-demo">EPP Vision</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitulo-demo">Sistema de detección de equipo de protección personal</div>',
        unsafe_allow_html=True,
    )
with col_badge:
    badge_placeholder = st.empty()
    badge_placeholder.markdown('<div class="badge-inactivo">⬤ INACTIVO</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Layout principal ──────────────────────────────────────────────────────────

col_video, col_panel = st.columns([3, 1], gap="large")

with col_video:
    frame_placeholder = st.empty()
    # Imagen de espera
    img_espera = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img_espera, "Presiona INICIAR para comenzar", (80, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 85, 100), 2)
    frame_placeholder.image(img_espera, channels="BGR", use_container_width=True)

with col_panel:
    st.markdown("#### 📊 Métricas en vivo")
    m1, m2 = st.columns(2)
    with m1:
        met_trabajadores = st.empty()
        met_trabajadores.markdown(
            '<div class="metrica-card"><div class="metrica-valor" style="color:#00e5ff">0</div>'
            '<div class="metrica-label">Trabajadores</div></div>', unsafe_allow_html=True
        )
    with m2:
        met_alertas = st.empty()
        met_alertas.markdown(
            '<div class="metrica-card"><div class="metrica-valor" style="color:#6b7280">0</div>'
            '<div class="metrica-label">Alertas</div></div>', unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 👷 Estado trabajadores")
    lista_trabajadores = st.empty()
    lista_trabajadores.markdown(
        '<div style="color:#6b7280;font-size:0.82rem">Sin detecciones aún…</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🕒 FPS")
    fps_placeholder = st.empty()
    fps_placeholder.markdown(
        '<span style="font-family:Space Mono,monospace;color:#6b7280">— fps</span>',
        unsafe_allow_html=True
    )

st.markdown("---")

# ── Botones de control ────────────────────────────────────────────────────────

bc1, bc2, bc3 = st.columns([1, 1, 4])
with bc1:
    iniciar = st.button("▶ INICIAR", use_container_width=True)
with bc2:
    detener = st.button("■ DETENER", use_container_width=True)


# ── Lógica de cámara ──────────────────────────────────────────────────────────

if "activo" not in st.session_state:
    st.session_state.activo = False

if iniciar:
    st.session_state.activo = True
if detener:
    st.session_state.activo = False

if st.session_state.activo:
    if not ruta_modelo or not Path(ruta_modelo).exists():
        st.error("❌ No se encontró el modelo. Verifica la ruta en el sidebar.")
        st.session_state.activo = False
        st.stop()

    # Importar módulos del proyecto
    try:
        from src.configuracion import cargar_configuracion
        from src.detectar import (
            detecciones_desde_resultado,
            anotar_fotograma,
            rotar_fotograma,
            nombre_visible,
        )
        configuracion = cargar_configuracion(None)
    except Exception as e:
        st.error(f"Error importando módulos del proyecto: {e}")
        st.stop()

    modelo = cargar_modelo(ruta_modelo)
    badge_placeholder.markdown('<div class="badge-ok">⬤ EN VIVO</div>', unsafe_allow_html=True)

    cap = cv2.VideoCapture(idx_cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    historial_fps: deque = deque(maxlen=10)
    contador = 0
    ultimas_detecciones = []
    ultimos_estados = []
    t_anterior = time.time()

    while st.session_state.activo:
        ok, frame = cap.read()
        if not ok:
            st.warning("No se pudo leer la cámara.")
            break

        contador += 1
        t_actual = time.time()
        dt = t_actual - t_anterior
        t_anterior = t_actual
        if dt > 0:
            historial_fps.append(1.0 / dt)

        # Inferencia cada N frames
        if (contador - 1) % saltar == 0 or not ultimas_detecciones:
            resultados = modelo.predict(
                source=frame,
                conf=confianza,
                device="cpu",
                imgsz=tamano,
                verbose=False,
            )
            ultimas_detecciones = detecciones_desde_resultado(resultados[0], configuracion)

        anotado, ultimos_estados = anotar_fotograma(
            frame.copy(), ultimas_detecciones, configuracion
        )

        # ── Actualizar video ──
        frame_placeholder.image(anotado, channels="BGR", use_container_width=True)

        # ── Actualizar métricas ──
        n_trabajadores = len(ultimos_estados)
        n_alertas = sum(1 for e in ultimos_estados if e.epp_faltante)

        color_alerta = "#ff6b6b" if n_alertas > 0 else "#6b7280"
        met_trabajadores.markdown(
            f'<div class="metrica-card"><div class="metrica-valor" style="color:#00e5ff">{n_trabajadores}</div>'
            f'<div class="metrica-label">Trabajadores</div></div>', unsafe_allow_html=True
        )
        met_alertas.markdown(
            f'<div class="metrica-card"><div class="metrica-valor" style="color:{color_alerta}">{n_alertas}</div>'
            f'<div class="metrica-label">Alertas</div></div>', unsafe_allow_html=True
        )

        # ── Lista de trabajadores ──
        if ultimos_estados:
            html_lista = ""
            for i, estado in enumerate(ultimos_estados, 1):
                tiene_alerta = bool(estado.epp_faltante)
                clase = "trabajador-item trabajador-alerta" if tiene_alerta else "trabajador-item"
                icono = "⚠️" if tiene_alerta else "✅"
                faltantes = ", ".join(nombre_visible(e) for e in sorted(estado.epp_faltante))
                detalle = f"Falta: {faltantes}" if faltantes else "EPP completo"
                html_lista += (
                    f'<div class="{clase}">'
                    f'<strong>{icono} Trabajador {i}</strong><br>'
                    f'<span style="color:#9ca3af;font-size:0.78rem">{detalle}</span>'
                    f'</div>'
                )
            lista_trabajadores.markdown(html_lista, unsafe_allow_html=True)
        else:
            lista_trabajadores.markdown(
                '<div style="color:#6b7280;font-size:0.82rem">Sin trabajadores en cuadro</div>',
                unsafe_allow_html=True
            )

        # ── FPS ──
        fps_prom = sum(historial_fps) / len(historial_fps) if historial_fps else 0
        fps_placeholder.markdown(
            f'<span style="font-family:Space Mono,monospace;color:#00e5ff">{fps_prom:.1f} fps</span>',
            unsafe_allow_html=True
        )

        # ── Badge ──
        if n_alertas > 0:
            badge_placeholder.markdown(
                '<div class="badge-alerta">⬤ ALERTA EPP</div>', unsafe_allow_html=True
            )
        else:
            badge_placeholder.markdown(
                '<div class="badge-ok">⬤ EN VIVO</div>', unsafe_allow_html=True
            )

    cap.release()
    badge_placeholder.markdown('<div class="badge-inactivo">⬤ DETENIDO</div>', unsafe_allow_html=True)
    st.session_state.activo = False