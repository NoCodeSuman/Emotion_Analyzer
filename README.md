# Multimodal AI Social Media Post Emotion Analyzer

A production-ready, fault-tolerant Python application built with Streamlit that analyzes social media post screenshots (e.g., from Facebook, LinkedIn, Twitter) and predicts the overall emotional sentiment of the post.

The system uses a **Multimodal Approach** by leveraging:
1. **Vision Engine (DeepFace / OpenCV)**: Detects human faces and extracts facial expressions/emotions.
2. **OCR Engine (EasyOCR)**: Extracts embedded text from the image.
3. **NLP Engine (Hugging Face Transformers)**: Analyzes the sentiment of the extracted text.
4. **Fusion Algorithm**: Intelligently combines the confidence scores of vision and NLP modules to output the final dominant emotion.

---

## Prerequisites
- **Python 3.8 to 3.11** 
- **GPU (Optional but Recommended)**: The app can run on CPU, but having a CUDA-enabled GPU will significantly speed up text extraction and transformer inferences.

---

## 🛠️ Installation & Virtual Environment Setup

We highly recommend using a virtual environment (`.venv`) to keep the dependencies isolated from your system Python.

### 1. Open your terminal
Navigate to the root directory of this project (`emotion_analyzer`):
```bash
cd /path/to/emotion_analyzer
```

### 2. Create the Virtual Environment
Run the following command to create a virtual environment named `.venv`:
```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment
You need to activate this environment every time you work on or run the project.

- **On Windows (Command Prompt / PowerShell):**
  ```powershell
  .venv\Scripts\activate
  ```
- **On macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```
*(You will know it is activated when you see `(.venv)` at the beginning of your terminal prompt.)*

### 4. Install Dependencies
With the virtual environment activated, install the required packages using the internal `pip`:
```bash
pip install -r requirements.txt
```

*(Note: The first time you run the application, libraries like DeepFace, Transformers, and EasyOCR will automatically download their pre-trained models. This can take a few minutes and requires a stable internet connection.)*

---

## 🚀 Running the Application

Make sure your virtual environment is still **activated**. Start the Streamlit server with:

```bash
streamlit run app.py
```

Streamlit will boot up the server and automatically open the application in your default web browser at **`http://localhost:8501`**.

---

## 💡 How to Use the Application

1. **Upload an Image**: 
   - On the web interface, click on the **"Browse files"** button or drag-and-drop an image (supported formats: `PNG`, `JPG`, `JPEG`).
   - Use a clear screenshot of a social media post that ideally has a human face and some text (captions).

2. **Wait for Processing**:
   - The application will display a spinner while it runs the Vision, OCR, and NLP pipelines.

3. **Explore the Results**:
   - **Original Image**: Shown on the left alongside the processed visual output on the right.
   - **Processed Visualizations**: The right column will show the image with green bounding boxes drawn around detected faces, highlighting their predicted emotion. It will also display the exact raw text extracted via OCR.
   - **Analytics Dashboard**: Scroll down to see the final computed metrics:
     - The dominant emotion purely from the face.
     - The dominant emotion purely from the text.
     - **The Final Fused Emotion** using our confidence-weighted algorithm.
     - A bar chart indicating the distribution of all predicted emotions.

---

## Error Handling & Graceful Bypassing
This application is designed to be fault-tolerant:
- **No Faces?** The Vision pipeline assigns `0` weight to vision, and the application does not crash.
- **No Text?** The OCR pipeline gracefully passes an empty string, and the system relies entirely on the Vision module.
