import cv2
import numpy as np
import easyocr
import re
import torch
from utils.logger import get_logger

logger = get_logger(__name__)

device_gpu = True if torch.cuda.is_available() else False
logger.info(f"OCR module using GPU: {device_gpu}")

try:
    reader = easyocr.Reader(['en'], gpu=device_gpu)
except Exception as e:
    logger.error(f"Failed to initialize EasyOCR: {e}")
    reader = None

def preprocess_image_for_ocr(image: np.ndarray) -> np.ndarray:
    """Preprocess image to maximize OCR accuracy."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Simple denoising
    denoised = cv2.medianBlur(gray, 3)
    return denoised

def extract_text(image: np.ndarray) -> str:
    """
    Detects regions and extracts text. Normalizes whitespace and removes specials.
    """
    if reader is None:
        logger.error("OCR Reader is unavailable.")
        return ""
        
    try:
        processed_img = preprocess_image_for_ocr(image)
        results = reader.readtext(processed_img)
        
        extracted_text = []
        for (bbox, text, prob) in results:
            if prob > 0.3:
                extracted_text.append(text)
                
        full_text = " ".join(extracted_text)
        
        full_text = re.sub(r'\s+', ' ', full_text)
        full_text = re.sub(r'[^\w\s.,!?-]', '', full_text).strip()
        
        if not full_text:
            logger.info("No text detected in the image. Bypassing.")
            
        return full_text
        
    except Exception as e:
        logger.error(f"Error during OCR extraction: {str(e)}")
        return ""
