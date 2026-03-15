import cv2
import numpy as np
from deepface import DeepFace
from typing import Dict, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)

def analyze_facial_emotion(image: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Detects faces, draws bounding boxes, and extracts dominant emotions & scores.
    Gracefully bypasses if no faces are detected.
    """
    try:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # enforce_detection is set to False to bypass gracefully when no face is found
        results = DeepFace.analyze(img_path=img_bgr, actions=['emotion'], enforce_detection=False)
        
        if not isinstance(results, list):
            results = [results]
            
        faces_detected = 0
        emotions_detected = {}
        
        for res in results:
            if 'region' in res and 'face_confidence' in res:
                # Discard low-confidence "faces" naturally caught when enforce_detection=False
                if res.get('face_confidence', 0) > 0.4:
                    faces_detected += 1
                    region = res['region']
                    x, y, w, h = region['x'], region['y'], region['w'], region['h']
                    
                    cv2.rectangle(img_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    dominant_emotion = res['dominant_emotion']
                    emotion_prob = res['emotion'].get(dominant_emotion, 0) / 100.0
                    
                    cv2.putText(img_bgr, f"{dominant_emotion} ({emotion_prob:.2f})", 
                                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    
                    emotions_detected[dominant_emotion] = max(emotions_detected.get(dominant_emotion, 0.0), emotion_prob)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        if faces_detected == 0:
            logger.info("No face detected in the image.")
            return {}, img_rgb
            
        return emotions_detected, img_rgb

    except Exception as e:
        logger.error(f"Error in vision module: {str(e)}")
        return {}, image
