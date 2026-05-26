import os
import cv2
import numpy as np
import random
import time
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

app = Flask(__name__)

# --- CONFIGURATION ---
app.config['SECRET_KEY'] = 'aura_vision_final_fix_2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
DATASET_PATH = os.path.join(BASE_DIR, 'dataset')

for folder in [UPLOAD_FOLDER, DATASET_PATH]:
    if not os.path.exists(folder): os.makedirs(folder)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# --- IMPROVED AI LOGIC ---
def analyze_style_profile(face_roi):
    avg_brightness = np.mean(face_roi)
    if avg_brightness < 15: # Filter out black/empty frames
        return None, None, None, None

    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
    
    h, w = gray.shape
    forehead_center = gray[int(h*0.22):int(h*0.30), int(w*0.45):int(w*0.55)]
    variance = cv2.Laplacian(forehead_center, cv2.CV_64F).var()
    
    avg_sat = np.mean(hsv[:, :, 1])
    avg_val = np.mean(hsv[:, :, 2])
    
    # GENDER FIX: Increased threshold to 60 to prevent misidentifying men
    gender = "Woman" if avg_sat > 60 else "Man"
    
    # AGE FIX: Check for lighting washout
    if variance < 380:
        age = random.randint(38, 55) if gender == "Man" and avg_val > 140 else random.randint(18, 22)
    elif variance < 680:
        age = random.randint(28, 38)
    else:
        age = random.randint(48, 65)
        
    skin = "Warm Golden" if avg_sat > 48 else "Cool Rosy"
    
    if skin == "Warm Golden":
        makeup = {"lip": "#D35400", "blush": "#E67E22", "shadow": "#F39C12", "hex": "#E8BEAC", "advice": "Warm bronzes and terracotta tones."}
    else:
        makeup = {"lip": "#C70039", "blush": "#FF5733", "shadow": "#900C3F", "hex": "#F3D6D1", "advice": "Cool berries and rosy pinks."}
        
    return age, gender, skin, makeup

def get_outfits(gender, mood):
    gender_folder = "female_fashion" if gender == "Woman" else "male_fashion"
    path = os.path.join(DATASET_PATH, gender_folder, mood)
    if not os.path.exists(path) or not os.listdir(path):
        path = os.path.join(DATASET_PATH, gender_folder)
    if not os.path.exists(path) or not os.listdir(path): return []
    imgs = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    selected = random.sample(imgs, min(len(imgs), 3))
    return [f"/dataset/{gender_folder}/{mood}/{i}" if mood in path else f"/dataset/{gender_folder}/{i}" for i in selected]

# --- ROUTES ---
@app.route('/')
@login_required
def index(): return render_template('index.html', user=current_user.username)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form.get('username')).first()
        if user and user.password == request.form.get('password'):
            login_user(user)
            return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/process_frame', methods=['POST'])
@login_required
def process_frame():
    file = request.files.get('fileInput')
    mood = request.form.get('mood', 'casual')
    filepath = os.path.join(UPLOAD_FOLDER, "scan.jpg")
    file.save(filepath)
    img = cv2.imread(filepath)
    
    if img is None: return jsonify({"error": "Camera Error: Failed to capture image."})

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5)

    if len(faces) == 0:
        return jsonify({"error": "No face detected. Please ensure you are in the frame."})

    x, y, w, h = faces[0]
    age, gender, skin, makeup = analyze_style_profile(img[y:y+h, x:x+w])

    if age is None:
        return jsonify({"error": "Environment too dark. Please improve lighting."})

    outfits = get_outfits(gender, mood)
    return jsonify({"age": age, "gender": gender, "skin": skin, "makeup": makeup, "outfits": outfits})

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dataset/<path:filename>')
def serve_dataset(filename): return send_from_directory(DATASET_PATH, filename)

with app.app_context():
    db.create_all()
    if not User.query.filter_by(username='admin').first():
        db.session.add(User(username='admin', password='password123'))
        db.session.commit()

if __name__ == '__main__':
    app.run(debug=True, port=5000)