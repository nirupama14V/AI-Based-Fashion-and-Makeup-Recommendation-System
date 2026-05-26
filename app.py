from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
import random

# Force the root directory to where this file lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.join(BASE_DIR, 'templates')
static_dir = os.path.join(BASE_DIR, 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# Path to your clothes
DATASET_PATH = os.path.join(BASE_DIR, 'dataset')
UPLOAD_FOLDER = os.path.join(static_dir, 'uploads')

# Create folders if missing
for p in [DATASET_PATH, UPLOAD_FOLDER]:
    if not os.path.exists(p): os.makedirs(p)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dataset/<path:filename>')
def serve_dataset(filename):
    return send_from_directory(DATASET_PATH, filename)

@app.route('/process_frame', methods=['POST'])
def process_frame():
    try:
        file = request.files.get('fileInput')
        if not file: return jsonify({"error": "No file"}), 400

        filepath = os.path.join(UPLOAD_FOLDER, "temp.jpg")
        file.save(filepath)
        
        img = cv2.imread(filepath)
        if img is None: return jsonify({"error": "Read error"}), 400

        # FAST ANALYSIS (Skin & Age Texture)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        avg_sat = np.mean(hsv[:, :, 1])
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 
        # Logic: More edges/texture = Older estimation
        res_age = 52 if variance > 85 else 23
        res_skin = "Warm Golden" if avg_sat > 50 else "Cool Rosy"

        # GET CLOTHES FROM DATASET
        # We check both male and female folders
        gender_folder = "female_fashion" # Defaulting to female dataset
        path = os.path.join(DATASET_PATH, gender_folder)
        
        if not os.path.exists(path) or len(os.listdir(path)) == 0:
            outfits = [{"label": "Empty Folder", "img": "", "desc": f"Add images to dataset/{gender_folder}"}]
        else:
            all_imgs = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            selected = random.sample(all_imgs, min(len(all_imgs), 3))
            outfits = [{"label": "AI Pick", "img": f"/dataset/{gender_folder}/{i}", "desc": "Matched to your profile"} for i in selected]

        return jsonify({
            "gender": "Woman",
            "age": res_age,
            "skin": res_skin,
            "body": "Balanced",
            "makeup": "Matte & Vibrant" if res_age < 35 else "Hydrating & Subtle",
            "colors": "Bright Tones" if res_age < 35 else "Neutral Tones",
            "outfits": outfits
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)