import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import os
from PIL import Image
import tempfile

# Page configuration
st.set_page_config(
    page_title="Emotion Recognition System",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        border: none;
        font-size: 16px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .emotion-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .title {
        text-align: center;
        color: #1f77b4;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="title">😊 Emotion Recognition System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Real-time facial emotion detection powered by Deep Learning</p>', unsafe_allow_html=True)

# Emotion labels and colors
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_COLORS = {
    "Angry": "#FF4B4B",
    "Disgust": "#9B59B6",
    "Fear": "#8B4513",
    "Happy": "#4CAF50",
    "Sad": "#3498DB",
    "Surprise": "#F39C12",
    "Neutral": "#95A5A6"
}

EMOTION_EMOJIS = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐"
}

# Load model and face cascade
@st.cache_resource
def load_emotion_model():
    """Load the trained emotion recognition model"""
    model_path = "models/_mini_XCEPTION.102-0.66.hdf5"
    if os.path.exists(model_path):
        model = load_model(model_path, compile=False)
        return model
    else:
        st.error(f"Model file not found at {model_path}")
        st.info("Please make sure the model file exists in the models/ directory")
        return None

@st.cache_resource
def load_face_detector():
    """Load Haar Cascade for face detection"""
    face_cascade_path = "haarcascade_files/haarcascade_frontalface_default.xml"
    if os.path.exists(face_cascade_path):
        return cv2.CascadeClassifier(face_cascade_path)
    else:
        st.error(f"Face cascade file not found at {face_cascade_path}")
        return None

def detect_emotion(frame, model, face_cascade):
    """Detect emotions in a frame"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    results = []
    
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Extract and preprocess face ROI
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (64, 64))
        roi_gray = roi_gray.astype("float") / 255.0
        roi_gray = img_to_array(roi_gray)
        roi_gray = np.expand_dims(roi_gray, axis=0)
        
        # Predict emotion
        preds = model.predict(roi_gray, verbose=0)[0]
        emotion_probability = np.max(preds)
        label = EMOTIONS[preds.argmax()]
        
        # Draw label on frame
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
        results.append({
            "emotion": label,
            "confidence": emotion_probability,
            "probabilities": dict(zip(EMOTIONS, preds))
        })
    
    return frame, results

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    mode = st.radio(
        "Select Mode",
        ["📷 Webcam (Real-time)", "🖼️ Upload Image", "📹 Upload Video", "ℹ️ About"],
        index=0
    )
    
    st.divider()
    
    if mode in ["📷 Webcam (Real-time)", "📹 Upload Video"]:
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05
        )
    
    st.divider()
    st.markdown("### 🎨 Emotion Colors")
    for emotion, color in EMOTION_COLORS.items():
        st.markdown(f"**{EMOTION_EMOJIS[emotion]} {emotion}**: <span style='color:{color}'>●</span>", unsafe_allow_html=True)

# Load model and detector
model = load_emotion_model()
face_cascade = load_face_detector()

if model is None or face_cascade is None:
    st.stop()

# Main content area
if mode == "📷 Webcam (Real-time)":
    st.header("📷 Real-time Emotion Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("Click 'Start Webcam' to begin emotion detection")
        run_webcam = st.checkbox("Start Webcam", value=False)
        
        FRAME_WINDOW = st.empty()
        
    with col2:
        st.subheader("📊 Detection Results")
        emotion_placeholder = st.empty()
        confidence_placeholder = st.empty()
        chart_placeholder = st.empty()
    
    if run_webcam:
        camera = cv2.VideoCapture(0)
        
        while run_webcam:
            ret, frame = camera.read()
            if not ret:
                st.error("Failed to access webcam")
                break
            
            # Detect emotions
            processed_frame, results = detect_emotion(frame, model, face_cascade)
            
            # Convert BGR to RGB for display
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            
            # Display frame
            FRAME_WINDOW.image(processed_frame, channels="RGB", use_container_width=True)
            
            # Display results
            if results:
                result = results[0]  # Show first detected face
                
                with emotion_placeholder.container():
                    st.markdown(f"### {EMOTION_EMOJIS[result['emotion']]} {result['emotion']}")
                
                with confidence_placeholder.container():
                    st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                
                with chart_placeholder.container():
                    st.bar_chart(result['probabilities'])
        
        camera.release()

elif mode == "🖼️ Upload Image":
    st.header("🖼️ Upload Image for Emotion Detection")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Read image
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image_np
        
        # Detect emotions
        processed_frame, results = detect_emotion(image_bgr, model, face_cascade)
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        
        # Display results
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.image(processed_frame, caption="Processed Image", use_container_width=True)
        
        with col2:
            if results:
                for idx, result in enumerate(results):
                    st.markdown(f"### Face {idx+1}")
                    st.markdown(f"**Emotion**: {EMOTION_EMOJIS[result['emotion']]} {result['emotion']}")
                    st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                    st.bar_chart(result['probabilities'])
                    st.divider()
            else:
                st.warning("No faces detected in the image")

elif mode == "📹 Upload Video":
    st.header("📹 Upload Video for Emotion Detection")
    
    uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        # Save uploaded video to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        
        st.info("Processing video... This may take a while.")
        
        # Process video
        cap = cv2.VideoCapture(tfile.name)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            video_placeholder = st.empty()
        
        with col2:
            stats_placeholder = st.empty()
        
        frame_count = 0
        emotion_counts = {emotion: 0 for emotion in EMOTIONS}
        
        process_video = st.button("Process Video")
        
        if process_video:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every 5th frame for speed
                if frame_count % 5 == 0:
                    processed_frame, results = detect_emotion(frame, model, face_cascade)
                    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    
                    video_placeholder.image(processed_frame, channels="RGB", use_container_width=True)
                    
                    # Count emotions
                    for result in results:
                        emotion_counts[result['emotion']] += 1
                    
                    # Display stats
                    with stats_placeholder.container():
                        st.subheader("📊 Emotion Statistics")
                        st.bar_chart(emotion_counts)
                
                frame_count += 1
            
            cap.release()
            st.success("Video processing complete!")

else:  # About
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ### 🎯 Overview
    This Emotion Recognition System uses **Deep Learning** to detect and classify human emotions in real-time.
    
    ### 🧠 Technology Stack
    - **Deep Learning Framework**: TensorFlow/Keras
    - **Model Architecture**: Mini-XCEPTION
    - **Face Detection**: Haar Cascade Classifier
    - **Frontend**: Streamlit
    - **Computer Vision**: OpenCV
    
    ### 😊 Supported Emotions
    The model can detect **7 different emotions**:
    """)
    
    cols = st.columns(4)
    for idx, (emotion, emoji) in enumerate(EMOTION_EMOJIS.items()):
        with cols[idx % 4]:
            st.markdown(f"### {emoji}")
            st.markdown(f"**{emotion}**")
    
    st.markdown("""
    ### 🚀 How It Works
    1. **Face Detection**: Uses Haar Cascade to detect faces in the image/video
    2. **Preprocessing**: Converts detected face to grayscale and resizes to 64x64
    3. **Emotion Classification**: Mini-XCEPTION CNN model predicts the emotion
    4. **Visualization**: Displays results with bounding boxes and confidence scores
    
    ### 📊 Model Details
    - **Input Size**: 64x64 grayscale images
    - **Architecture**: Mini-XCEPTION (lightweight CNN)
    - **Training Dataset**: FER2013
    - **Number of Classes**: 7 emotions
    
    ### 💡 Tips for Best Results
    - Ensure good lighting conditions
    - Face the camera directly
    - Keep a neutral background
    - Avoid extreme angles
    
    ### 🔧 Features
    - ✅ Real-time webcam emotion detection
    - ✅ Image upload and analysis
    - ✅ Video processing with statistics
    - ✅ Confidence scores for predictions
    - ✅ Multiple face detection
    - ✅ Interactive visualizations
    """)
    
    st.divider()
    
    st.markdown("""
    ### 🎓 Model Training
    The model was trained on the **FER2013 dataset** which contains:
    - 35,887 grayscale images
    - 48x48 pixel resolution
    - 7 emotion categories
    
    ### 📈 Performance Metrics
    Check the model files for specific accuracy metrics.
    """)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>Built with ❤️ using Streamlit and TensorFlow</p>
        <p>Emotion Recognition System v1.0</p>
    </div>
""", unsafe_allow_html=True)
