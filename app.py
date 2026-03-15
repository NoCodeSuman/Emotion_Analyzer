import streamlit as st
import numpy as np
from PIL import Image

from modules.vision import analyze_facial_emotion
from modules.ocr import extract_text
from modules.nlp import analyze_text_sentiment
from modules.fusion import fuse_emotions
from utils.logger import get_logger

logger = get_logger(__name__)

st.set_page_config(
    page_title="Multimodal Emotion Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🧠 Multimodal AI Social Media Post Emotion Analyzer")
    st.markdown("""
    Upload a social media post screenshot. The system will analyze:
    1. **Facial Expressions** (Vision)
    2. **Post Text/Captions** (OCR + NLP)
    And fuse the modalities to predict the overall emotion.
    """)

    uploaded_file = st.file_uploader("Choose an image (PNG/JPG/JPEG)...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert('RGB')
            image_np = np.array(image)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)
                
            with st.spinner('Analyzing modalities (Vision, OCR, NLP)...'):
                # 1. Vision Pipeline
                vision_emotions, processed_img = analyze_facial_emotion(image_np)
                
                # 2. OCR Pipeline
                extracted_text = extract_text(image_np)
                
                # 3. NLP Pipeline
                if extracted_text:
                    nlp_emotions = analyze_text_sentiment(extracted_text)
                else:
                    nlp_emotions = {}
                    
                # 4. Fusion Engine
                final_emotion, final_conf, normalized_scores = fuse_emotions(vision_emotions, nlp_emotions)
            
            with col2:
                st.subheader("Processed Visualizations")
                st.image(processed_img, caption="Face Detection & Emotion", use_container_width=True)
                
                st.markdown("**Extracted Text (OCR)**:")
                if extracted_text:
                    st.info(f"{extracted_text}")
                else:
                    st.warning("No text detected.")
                
            st.divider()
            st.subheader("Analytics Dashboard")
            
            metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
            
            # Helper to extract top emotion and conf for display
            vis_emo_disp = list(vision_emotions.keys())[0].capitalize() if vision_emotions else "None"
            vis_conf_disp = f"{list(vision_emotions.values())[0]:.2f}" if vision_emotions else "0.00"
            
            nlp_emo_disp = list(nlp_emotions.keys())[0].capitalize() if nlp_emotions else "None"
            nlp_conf_disp = f"{list(nlp_emotions.values())[0]:.2f}" if nlp_emotions else "0.00"
            
            with metrics_col1:
                st.metric(label="Vision Dominant Emotion", value=vis_emo_disp, delta=f"{vis_conf_disp} conf")
                          
            with metrics_col2:
                st.metric(label="NLP Dominant Emotion", value=nlp_emo_disp, delta=f"{nlp_conf_disp} conf")
                          
            with metrics_col3:
                st.metric(label="Fused Final Emotion", value=final_emotion, delta=f"{final_conf:.2f} conf", delta_color="normal")
                          
            if normalized_scores:
                st.markdown("### Fused Confidence Distribution")
                st.bar_chart(normalized_scores)
                
        except Exception as e:
            logger.error(f"Application error: {e}")
            st.error(f"An unexpected error occurred processing the image: {e}")

if __name__ == "__main__":
    main()
