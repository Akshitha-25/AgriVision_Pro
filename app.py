
import streamlit as st
from pathlib import Path
from PIL import Image
import pandas as pd
import plotly.express as px
import numpy as np
from ultralytics import YOLO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgriVision Pro - Precision Weed Management",
    page_icon="🌿",
    layout="wide"
)


# ==========================================
# PROJECT AND MODEL PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "sesame_weed_yolov8n-3"
    / "weights"
    / "best.pt"
)


# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem;
    color: #2E7D32;
    font-weight: bold;
}
.stMetric {
    background-color: #f0f7f4;
    padding: 10px;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="main-title">🌿 AgriVision Pro: Smart Crop & Weed Command Center</p>',
    unsafe_allow_html=True
)


# ==========================================
# SIDEBAR CONTROLS
# ==========================================

st.sidebar.header("⚙️ Model Controls")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold", 0.10, 1.00, 0.35, 0.05
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold (NMS)", 0.10, 1.00, 0.45, 0.05
)

st.sidebar.header("🎨 Display Settings")

show_crops = st.sidebar.checkbox("Highlight Crops", value=True)
show_weeds = st.sidebar.checkbox("Highlight Weeds", value=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model(model_file):
    return YOLO(str(model_file))


if not MODEL_PATH.is_file():
    st.error("❌ Trained YOLO model not found!")

    st.write("Expected model location:")

    st.code(str(MODEL_PATH))

    st.info(
        "Please upload best.pt to the GitHub repository "
        "at the expected location and redeploy."
    )

    st.stop()


try:
    model = load_model(MODEL_PATH)
    st.sidebar.success("⚡ Model Active")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_files = st.file_uploader(
    "Upload Field Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)


if uploaded_files:

    selected_file = st.selectbox(
        "Select Image to Display",
        [f.name for f in uploaded_files]
    )

    file_map = {f.name: f for f in uploaded_files}
    target_file = file_map[selected_file]

    try:
        image = Image.open(target_file).convert("RGB")

    except Exception as e:
        st.error(f"Unable to open image: {e}")
        st.stop()


    # ======================================
    # CLASS SELECTION
    # ======================================

    selected_classes = []

    if show_crops:
        selected_classes.append(0)

    if show_weeds:
        selected_classes.append(1)

    if not selected_classes:
        st.warning("Please enable at least one detection category.")

        st.stop()


    # ======================================
    # YOLO INFERENCE
    # ======================================

    try:
        results = model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            classes=selected_classes,
            verbose=False
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()


    # ======================================
    # EXTRACT DETECTION DATA
    # ======================================

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:

        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

    else:

        cls_ids = np.array([], dtype=int)
        confs = np.array([], dtype=float)


    crop_count = int(np.sum(cls_ids == 0))
    weed_count = int(np.sum(cls_ids == 1))

    total_count = crop_count + weed_count

    weed_density = (
        weed_count / total_count * 100
        if total_count > 0 else 0
    )


    # ======================================
    # METRICS SECTION
    # ======================================

    st.markdown("### 📈 Detection Summary")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Total Objects", total_count)
    m2.metric("Crops Identified 🌱", crop_count)
    m3.metric("Weeds Identified 🌾", weed_count)
    m4.metric("Weed Density %", f"{weed_density:.1f}%")


    st.markdown("---")


    # ======================================
    # IMAGE DISPLAY
    # ======================================

    col_img1, col_img2 = st.columns(2)

    with col_img1:

        st.subheader("Original Aerial Capture")

        st.image(
            image,
            use_container_width=True
        )

    with col_img2:

        st.subheader("Real-Time Object Detection")

        # YOLO plot returns BGR; convert to RGB
        res_plotted = results[0].plot()
        res_plotted = res_plotted[:, :, ::-1]

        st.image(
            res_plotted,
            use_container_width=True
        )


    # ======================================
    # FIELD HEALTH ANALYTICS
    # ======================================

    st.markdown("---")
    st.markdown("### 📊 Field Health Analytics")

    col_chart1, col_chart2 = st.columns(2)


    with col_chart1:

        chart_data = pd.DataFrame({
            "Category": ["Crop", "Weed"],
            "Count": [crop_count, weed_count]
        })

        fig = px.pie(
            chart_data,
            values="Count",
            names="Category",
            color="Category",
            color_discrete_map={
                "Crop": "#2E7D32",
                "Weed": "#D32F2F"
            },
            title="Crop vs Weed Ratio",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with col_chart2:

        if len(confs) > 0:

            df_conf = pd.DataFrame({
                "Confidence": confs,
                "Class": [
                    "Crop" if c == 0 else "Weed"
                    for c in cls_ids
                ]
            })

            fig_hist = px.histogram(
                df_conf,
                x="Confidence",
                color="Class",
                nbins=10,
                color_discrete_map={
                    "Crop": "#2E7D32",
                    "Weed": "#D32F2F"
                },
                title="Detection Confidence Distribution"
            )

            st.plotly_chart(
                fig_hist,
                use_container_width=True
            )

        else:

            st.info("No objects detected in this image.")


    # ======================================
    # EXPORT FIELD REPORT
    # ======================================

    st.markdown("---")
    st.markdown("### 📥 Export Field Data")

    report_df = pd.DataFrame([{
        "Filename": target_file.name,
        "Total Objects": total_count,
        "Crop Count": crop_count,
        "Weed Count": weed_count,
        "Weed Density (%)": round(weed_density, 2),
        "Confidence Threshold": conf_threshold,
        "IoU Threshold": iou_threshold
    }])

    csv = report_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Analysis Report (CSV)",
        data=csv,
        file_name=f"field_analysis_{target_file.name}.csv",
        mime="text/csv"
    )


else:

    st.info(
        "👆 Please upload one or more agricultural images "
        "to launch interactive analysis."
    )

    st.markdown(
        "### 🌱 Welcome to AgriVision Pro\n"
        "Upload agricultural field images to identify crops "
        "and weeds using YOLO object detection."
    )
