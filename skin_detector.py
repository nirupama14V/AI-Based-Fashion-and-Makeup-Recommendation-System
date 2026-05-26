import numpy as np

def detect_skin_type(features):
    score = np.mean(features)

    if score < 0.3:
        return "Dry Skin"
    elif score < 0.6:
        return "Normal Skin"
    elif score < 0.8:
        return "Combination Skin"
    else:
        return "Oily Skin"