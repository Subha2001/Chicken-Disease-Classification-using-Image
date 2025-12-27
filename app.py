import streamlit as st
import os
from PIL import Image
import numpy as np
from cnnClassifier.pipeline.predict import PredictionPipeline

# Page configuration
st.set_page_config(
    page_title="Chicken Disease Classification",
    page_icon="🐔",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1b2d6b;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .healthy {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .disease {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #dc3545;
    }
    .stButton>button {
        width: 100%;
        background-color: #1b2d6b;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #363e75;
    }
    </style>
""", unsafe_allow_html=True)


def save_uploaded_file(uploaded_file, filename="inputImage.jpg"):
    """Save uploaded file to disk"""
    with open(filename, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return filename


def run_training():
    """Run the training pipeline"""
    with st.spinner("Training in progress... This may take a while."):
        os.system("python main.py")
    st.success("Training completed successfully!")


def main():
    # Header
    st.markdown('<h1 class="main-header">🐔 Chicken Disease Classification</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Options")
        st.markdown("---")
        
        # Training section
        st.subheader("🎯 Model Training")
        st.write("Train the model with new data")
        if st.button("🚀 Start Training", key="train_btn"):
            run_training()
        
        st.markdown("---")
        st.subheader("📋 About")
        st.info("""
        This application classifies chicken fecal images to detect:
        - **Healthy** chickens
        - **Coccidiosis** disease
        
        Upload an image to get predictions!
        """)
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png"],
            help="Upload a chicken fecal image for classification"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.subheader("🔍 Prediction Results")
        
        if uploaded_file is not None:
            # Predict button
            if st.button("🔮 Predict", key="predict_btn"):
                with st.spinner("Analyzing image..."):
                    # Save the uploaded file
                    filename = save_uploaded_file(uploaded_file)
                    
                    # Create prediction pipeline and predict
                    classifier = PredictionPipeline(filename)
                    result = classifier.predict()
                    
                    prediction = result[0]["image"]
                    
                    # Display result with appropriate styling
                    if prediction == "Healthy":
                        st.markdown(
                            f'<div class="prediction-box healthy">✅ {prediction}</div>',
                            unsafe_allow_html=True
                        )
                        st.balloons()
                        st.success("The chicken appears to be healthy!")
                    else:
                        st.markdown(
                            f'<div class="prediction-box disease">⚠️ {prediction}</div>',
                            unsafe_allow_html=True
                        )
                        st.warning("Coccidiosis detected! Please consult a veterinarian.")
                    
                    # Additional info
                    st.markdown("---")
                    st.info(f"**Prediction:** {prediction}")
        else:
            st.info("👆 Please upload an image to get predictions")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Chicken Disease Classification System | Built with Streamlit 🚀"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
