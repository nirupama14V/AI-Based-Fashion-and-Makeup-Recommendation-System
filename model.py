import cv2
import numpy as np
# Attempt direct internal import to bypass the AttributeError
try:
    import mediapipe as mp
    from mediapipe.python.solutions import pose as mp_pose
    from mediapipe.python.solutions import drawing_utils as mp_drawing
    print("✅ MediaPipe internal modules linked successfully.")
except ImportError:
    mp_pose = None
    print("⚠️ MediaPipe internal path error. Using fallback logic.")

def extract_body_attributes(image_path):
    """
    Analyzes body proportions using MediaPipe Pose Landmarks.
    Calculates Hip-to-Shoulder ratio to determine body shape.
    """
    image = cv2.imread(image_path)
    if image is None:
        return "Not Detected"

    # Initialize Pose Engine
    if mp_pose:
        with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose_engine:
            results = pose_engine.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            if results.pose_landmarks:
                # Landmark indices: 11/12 (Shoulders), 23/24 (Hips)
                landmarks = results.pose_landmarks.landmark
                
                # Calculate widths using Euclidean distance logic
                shoulder_width = abs(landmarks[11].x - landmarks[12].x)
                hip_width = abs(landmarks[23].x - landmarks[24].x)

                # Ratio Logic
                ratio = hip_width / shoulder_width if shoulder_width > 0 else 1

                if ratio > 1.05:
                    return "Pear (Triangle)"
                elif ratio < 0.95:
                    return "Inverted Triangle"
                elif 0.95 <= ratio <= 1.05:
                    # Check for waist indentation (simplified for BCA level)
                    return "Hourglass / Rectangle"
                else:
                    return "Balanced"
            
    # Fallback if MediaPipe fails or no landmarks found
    return "Average Build"

def get_makeup_recommendation(skin_tone):
    """
    Mapping logic for cosmetic recommendations based on skin analysis.
    """
    if skin_tone == "Warm Golden":
        return {
            "foundation": "Golden Beige",
            "palette": "Earth tones, Terracotta, Bronzes",
            "hex": "#E8BEAC"
        }
    else:
        return {
            "foundation": "Cool Ivory",
            "palette": "Berry tones, Mauve, Silver-pinks",
            "hex": "#F3D6D1"
        }