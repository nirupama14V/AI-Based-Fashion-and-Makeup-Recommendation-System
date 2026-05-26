# AI-BASED MAKEUP AND FASHION RECOMMENDATION SYSTEM
An AI-powered system for personalized fashion & makeup recommendations with real-time camera analysis.

# Project Overview
This project is a Flask-based AI application that provides fashion and makeup recommendations using computer vision and image analysis. The system analyzes user features to provide a customized "Aura Profile."

The system detects:

✔ Skin Tone: (Warm Golden vs. Cool Rosy)

✔ Skin Type: (Dry, Normal, Combination, Oily)

✔ Demographics: (Estimated Age and Gender)

✔ Outfit Recommendations: (Based on Gender and Mood: Casual/Work/Party)

✔ Makeup Palette: (Suggested Hex codes for Lips, Blush, and Shadow)



# Features

# 🎨 AI Analysis
Advanced Skin Analysis: Uses HSV color space and pixel intensity mapping.

Texture Mapping: Uses Laplacian Variance to detect skin smoothness for age estimation.

Dynamic Recommendations: Generates outfits based on dataset/ folder paths.


# 📸 Interaction Features
Live Camera Stream: Real-time preview using the browser's getUserMedia API.

Instant Processing: Captures a frame, converts it to a Blob, and sends it to the Flask backend via AJAX.

Image Upload: Supports manual file selection for static image analysis.

# 🔐 Security & Data
User Authentication: Login/Logout system using Flask-Login.

Database: SQLite integration with SQLAlchemy for user management.

# 🗂 Project Structure

AI-Fashion-Platform/
│── app.py                 # Main Flask Backend & AI Logic
│── gender_model.h5        # Pre-trained Keras Model
│── /templates             
│   ├── index.html         # Main Dashboard
│   └── login.html         # Authentication Page
│── /static                
│   ├── /uploads           # Temp storage for processed frames
│   └── /styles.css        # Custom CSS (Tailwind used via CDN)
│── /dataset               # Fashion images (Organized by Gender/Mood)
│── /instance              # SQLite Database folder
└── README.md

# 🛠 Technologies Used
🔹 Backend & Database
Python 3

Flask (Web Framework)

Flask-SQLAlchemy (Database ORM)

Flask-Login (Session Management)

🔹 AI / Image Processing
OpenCV (cv2): Face detection and image filtering.

NumPy: Mathematical analysis of pixel arrays.

TensorFlow/Keras: Deep Learning model for gender verification.

🔹 Frontend
Tailwind CSS: Modern UI styling.

JavaScript (ES6): Camera API handling and Fetch/AJAX requests.

# 🔍 AI Logic Explanation (Technical)
#  1. Skin Type Detection (Reflectivity Analysis)
   The system calculates the mean intensity of the Face ROI
   Formula: Score = mean(Face_ROI)/255
   Logic: High scores (shining/bright) indicate high sebum levels (Oily), while low scores indicate Dry skin.

# 2. Skin Tone & Gender (HSV Analysis)
  The image is converted to HSV (Hue, Saturation, Value).
  Tone: If Saturation > 48, classified as Warm Golden. If lower, Cool Rosy.
  Gender: Threshold-based saturation analysis (Sat > 60 usually indicates female-leaning aesthetic features in this specific logic).

# 3. Age Estimation (Laplacian Variance)
  The system isolates the forehead region and applies a Laplacian Filter to calculate variance.
  Logic: High variance indicates more "edges" (texture/lines), mapped to older age groups. Low variance indicates smoother skin, mapped to younger groups.

# 4. Recommendation Engine
  The backend maps the Gender and selected Mood to the local dataset/ directory. It uses random.sample() to pick three unique outfits from the corresponding sub-folders.

# 🏁 How to Run
  Install dependencies: pip install flask flask_sqlalchemy flask_login opencv-python numpy tensorflow

  Place your gender_model.h5 in the root folder.

  Organize your dataset/ folder with male_fashion and female_fashion subdirectories.

  Run the app: python app.py

  Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.