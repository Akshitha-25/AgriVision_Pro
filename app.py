import streamlit as st
from PIL import Image
import pandas as pd
import plotly.express as px
from ultralytics import YOLO

# Page Configuration
st.set_page_config(
    page_title="AgriVision Pro - Precision Weed Management",
    page_icon="🌿",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .main-title { font-size: 2.2rem; color: #2E7D32; font-weight: bold; }
    .stMetric { background-color: #f0f7f4; padding: 10px; border-radius: 8px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🌿 AgriVision Pro: Smart Crop & Weed Command Center</p>', unsafe_allow_html=True)

# Sidebar Controls
st.sidebar.header("⚙️ Model Controls")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 1.00, 0.35, 0.05)
iou_threshold = st.sidebar.slider("IoU Threshold (NMS)", 0.10, 1.00, 0.45, 0.05)

st.sidebar.header("🎨 Display Settings")
show_crops = st.sidebar.checkbox("Highlight Crops", value=True)
show_weeds = st.sidebar.checkbox("Highlight Weeds", value=True)

# Model Loading
model_path = r'runs\detect\sesame_weed_yolov8n-3\weights\best.pt'

@st.cache_resource
def load_model(path):
    return YOLO(path)

try:
    model = load_model(model_path)
    st.sidebar.success("⚡ Model active")
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")
    st.stop()

# Interactive File Upload (Supports Multiple Files)
uploaded_files = st.file_uploader(
    "Upload Field Images", 
    type=["jpg", "jpeg", "png"], 
    accept_multiple_files=True
)

if uploaded_files:
    # Selected file tabs if multiple uploaded
    selected_file = st.selectbox("Select Image to Display", [f.name for f in uploaded_files])
    file_map = {f.name: f for f in uploaded_files}
    target_file = file_map[selected_file]

    image = Image.open(target_file)
    
    # Run Inference
    results = model.predict(
        image, 
        conf=conf_threshold, 
        iou=iou_threshold,
        classes=[i for i, show in enumerate([show_crops, show_weeds]) if show]
    )

    # Extract Detection Data
    boxes = results[0].boxes
    cls_ids = boxes.cls.cpu().numpy().astype(int) if len(boxes) > 0 else []
    confs = boxes.conf.cpu().numpy() if len(boxes) > 0 else []
    
    crop_count = (cls_ids == 0).sum()
    weed_count = (cls_ids == 1).sum()
    total_count = crop_count + weed_count

    # Metrics Section
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Objects", total_count)
    m2.metric("Crops Identified 🌱", crop_count)
    m3.metric("Weeds Identified 🌾", weed_count)
    
    weed_density = (weed_count / total_count * 100) if total_count > 0 else 0
    m4.metric("Weed Density %", f"{weed_density:.1f}%")

    st.markdown("---")

    col_img1, col_img2 = st.columns(2)
    
    with col_img1:
        st.subheader("Original Aerial Capture")
        st.image(image, use_container_width=True)
        
    with col_img2:
        st.subheader("Real-Time Object Segmentation")
        res_plotted = results[0].plot()
        st.image(res_plotted, use_container_width=True)

    # Interactive Visual Analytics Section
    st.markdown("### 📊 Field Health Analytics")
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        # Pie Chart
        chart_data = pd.DataFrame({
            "Category": ["Crop", "Weed"],
            "Count": [crop_count, weed_count]
        })
        fig = px.pie(
            chart_data, 
            values="Count", 
            names="Category", 
            color="Category",
            color_discrete_map={"Crop": "#2E7D32", "Weed": "#D32F2F"},
            title="Crop vs Weed Ratio",
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_chart2:
        # Confidence Score Histogram
        if len(confs) > 0:
            df_conf = pd.DataFrame({"Confidence": confs, "Class": ["Crop" if c==0 else "Weed" for c in cls_ids]})
            fig_hist = px.histogram(
                df_conf, 
                x="Confidence", 
                color="Class", 
                nbins=10,
                color_discrete_map={"Crop": "#2E7D32", "Weed": "#D32F2F"},
                title="Detection Confidence Distribution"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # Export Report Feature
    st.markdown("### 📥 Export Field Data")
    report_df = pd.DataFrame([{
        "Filename": target_file.name,
        "Total Objects": total_count,
        "Crop Count": crop_count,
        "Weed Count": weed_count,
        "Weed Density (%)": round(weed_density, 2),
        "Conf Threshold": conf_threshold
    }])
    
    csv = report_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Analysis Report (CSV)",
        data=csv,
        file_name=f"field_analysis_{target_file.name}.csv",
        mime="text/csv"
    )
else:
    st.info("👆 Please upload one or more agricultural images to launch interactive analysis.")