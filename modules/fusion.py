from typing import Dict, Tuple

def fuse_emotions(vision_emotions: Dict[str, float], nlp_emotions: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
    """
    Confidence-Weighted Fusion algorithm.
    Final_Score = (Face_Emotion * Face_Confidence) + (Text_Emotion * Text_Confidence)
    
    Returns:
        Tuple: (Final Emotion, Final Confidence, Combined Normalized Scores)
    """
    combined_scores = {}
    
    def normalize_label(label: str) -> str:
        label = label.lower()
        mapping = {
            'joy': 'happy',
            'sadness': 'sad',
            'anger': 'angry',
            'love': 'love' # Included as requested in standard mapping
        }
        return mapping.get(label, label)
        
    for emotion, conf in vision_emotions.items():
        norm_emp = normalize_label(emotion)
        combined_scores[norm_emp] = combined_scores.get(norm_emp, 0.0) + conf
        
    for emotion, conf in nlp_emotions.items():
        norm_emp = normalize_label(emotion)
        combined_scores[norm_emp] = combined_scores.get(norm_emp, 0.0) + conf
        
    if not combined_scores:
        return "Neutral", 0.0, {}
        
    total_score = sum(combined_scores.values())
    
    normalized_scores = {}
    best_emotion = "Neutral"
    best_score = 0.0
    
    for emp, score in combined_scores.items():
        norm = score / total_score if total_score > 0 else 0
        normalized_scores[emp] = norm
        if norm > best_score:
            best_score = norm
            best_emotion = emp
            
    best_emotion = best_emotion.capitalize()
    
    return best_emotion, best_score, normalized_scores
