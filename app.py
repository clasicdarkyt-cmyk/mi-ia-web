import streamlit as st
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import cv2
import numpy as np

# ─────────────────────────────────────────────
# Configuración de la página
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IA Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 Reconocedor de Dígitos en Tiempo Real")
st.write("Dibuja un número del **0 al 9** en el recuadro negro y la IA lo reconocerá.")

# ─────────────────────────────────────────────
# 1. Cargar el modelo guardado
# ─────────────────────────────────────────────
@st.cache_resource
def load_my_model():
    """Carga el modelo entrenado desde disco. Se cachea para no recargarlo en cada interacción."""
    return tf.keras.models.load_model('modelo_mnist.keras')

try:
    model = load_my_model()
    st.success("✅ Modelo cargado correctamente.")
except Exception as e:
    st.error(f"❌ No se pudo cargar el modelo: {e}")
    st.stop()

# ─────────────────────────────────────────────
# 2. Crear el lienzo (Canvas) para dibujar
# ─────────────────────────────────────────────
st.subheader("✏️ Lienzo de dibujo")

col1, col2 = st.columns([1, 1])

with col1:
    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=20,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

# ─────────────────────────────────────────────
# 3. Procesar el dibujo y predecir
# ─────────────────────────────────────────────
with col2:
    if canvas_result.image_data is not None:
        # Verificar que el usuario haya dibujado algo (no solo el fondo negro)
        imagen_raw = canvas_result.image_data.astype('uint8')
        pixeles_activos = np.sum(imagen_raw[:, :, :3] > 10)

        if pixeles_activos > 100:  # Umbral mínimo de píxeles dibujados
            # Convertir el dibujo a 28x28 píxeles (formato MNIST)
            img_gray = cv2.resize(imagen_raw, (28, 28))
            img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGRA2GRAY)
            img_norm = img_gray / 255.0  # Normalizar a [0, 1]

            # Predicción del modelo
            pred = model.predict(img_norm.reshape(1, 28, 28, 1), verbose=0)
            clase = int(np.argmax(pred))
            confianza = float(np.max(pred))

            # ─────────────────────────────────────────
            # 4. Mostrar resultados con Umbral de Seguridad
            # ─────────────────────────────────────────
            st.markdown("### 🤖 Resultado de la IA")
            st.markdown(f"## Dígito detectado: `{clase}`")

            if confianza < 0.80:
                st.warning(
                    f"⚠️ **Confianza baja** ({confianza:.2%}).\n\n"
                    "¿Podrías dibujar más claro y centrado?"
                )
            elif confianza < 0.95:
                st.info(f"🔵 Confianza media: **{confianza:.2%}**")
            else:
                st.success(f"✅ Confianza alta: **{confianza:.2%}**")

            # Barra de progreso de confianza
            st.progress(confianza)

            # ─────────────────────────────────────────
            # 5. Visualización de probabilidades (todos los dígitos)
            # ─────────────────────────────────────────
            st.markdown("### 📊 Probabilidades por dígito")
            prob_dict = {str(i): float(pred[0][i]) for i in range(10)}
            st.bar_chart(prob_dict)

        else:
            st.info("👆 Dibuja un número en el lienzo de la izquierda.")
    else:
        st.info("👆 Dibuja un número en el lienzo de la izquierda.")

# ─────────────────────────────────────────────
# 6. Pie de página informativo
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "🎓 **Práctica 12 — Despliegue y Visualización Interactiva** | "
    "Proyecto I: Introducción a la IA | Universitat Politècnica de València — Campus d'Alcoi"
)
