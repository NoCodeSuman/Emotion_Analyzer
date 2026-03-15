import torch
from transformers import pipeline
from typing import Dict
from utils.logger import get_logger

logger = get_logger(__name__)

# Hardware Acceleration: Detect CUDA
device = 0 if torch.cuda.is_available() else -1
logger.info(f"NLP module using device ID: {device} (0=GPU, -1=CPU)")

try:
    emotion_classifier = pipeline(
        "text-classification", 
        model="j-hartmann/emotion-english-distilroberta-base",
        device=device,
        top_k=1
    )
except Exception as e:
    logger.error(f"Failed to load NLP model: {e}")
    emotion_classifier = None

def analyze_text_sentiment(text: str) -> Dict[str, float]:
    """
    Analyzes text and returns the dominant emotion and confidence score.
    Returns:
        Dictionary with emotion as key and confidence score as value.
    """
    if not text.strip():
        logger.info("Empty text provided to NLP module. Bypassing gracefully.")
        return {}
        
    if emotion_classifier is None:
        logger.error("NLP classifier is unavailable.")
        return {}
        
    try:
        results = emotion_classifier(text)
        
        # Pipeline with top_k=1 returns a list or a list of lists 
        if isinstance(results, list):
            if isinstance(results[0], list):
                best_emotion = results[0][0]
            else:
                best_emotion = results[0]
        else:
            best_emotion = results
            
        label = best_emotion['label']
        score = float(best_emotion['score'])
        
        return {label: score}
        
    except Exception as e:
        logger.error(f"Error during NLP inference: {str(e)}")
        return {}
