"""
PlantCare AI - Advanced Plant Disease Detection
Flask app with Login, History, Settings. MobileNetV2 + demo fallback.
"""
import os
import uuid
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

from config import (
    UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_CONTENT_LENGTH,
    IMG_SIZE, MODEL_PATH, DISEASE_CLASSES, get_remedy, parse_plant_disease
)
from database import get_db, init_db, login_required

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get('SECRET_KEY', 'plantcare-ai-secret-2026')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
init_db()

model = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model():
    global model
    if model is None and os.path.exists(MODEL_PATH):
        try:
            from tensorflow import keras
            model = keras.models.load_model(MODEL_PATH)
            return True
        except Exception as e:
            print(f"Model load error: {e}")
            return False
    return model is not None


def preprocess_image(image_path):
    img = Image.open(image_path)
    img = img.convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def _demo_predict(image_path):
    """Improved demo: uses color variance and brown/yellow % to detect disease."""
    try:
        img = Image.open(image_path).convert('RGB').resize((128, 128))
        pixels = np.array(img)
        r, g, b = pixels[:,:,0].flatten(), pixels[:,:,1].flatten(), pixels[:,:,2].flatten()

        # Color statistics
        mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
        std_r, std_g, std_b = np.std(r), np.std(g), np.std(b)
        color_variance = (std_r + std_g + std_b) / 3

        # Pixel classification
        total = len(r)
        green_pct = np.sum((g > r) & (g > b) & (g > 60)) / total * 100
        brown_pct = np.sum((r > 80) & (g > 40) & (g < r) & (b < 100)) / total * 100
        yellow_pct = np.sum((r > 120) & (g > 120) & (b < 100)) / total * 100
        dark_pct = np.sum((r < 80) & (g < 80) & (b < 80)) / total * 100

        # Disease indicators: high variance (spots), brown/yellow pixels, low green
        disease_score = (color_variance / 100) + (brown_pct + yellow_pct) / 30 + (100 - green_pct) / 100
        healthy_score = green_pct / 80 - (brown_pct + yellow_pct) / 50 - (color_variance / 150)

        # Stricter: prefer diseased when there are clear disease signs
        if brown_pct > 8 or yellow_pct > 10 or color_variance > 55:
            # Likely diseased - pick by color hints
            if mean_r > mean_g and mean_r > 100:
                label = 'Corn_(maize)___Common_rust_'
            elif mean_r > mean_g and mean_b < 80:
                label = 'Tomato___Early_blight'
            elif brown_pct > yellow_pct:
                label = 'Potato___Late_blight'
            elif yellow_pct > 5:
                label = 'Tomato___Septoria_leaf_spot'
            else:
                label = 'Tomato___Bacterial_spot'
        elif green_pct > 65 and color_variance < 45 and brown_pct < 5:
            label = 'Tomato___healthy'
        elif green_pct > 55:
            label = 'Potato___healthy'
        else:
            # Uncertain - default to disease for safety
            label = 'Tomato___Early_blight'

        remedy_info = get_remedy(label)
        plant_type, disease_name, is_healthy = parse_plant_disease(label)
        return [{
            'plant_type': plant_type, 'disease': disease_name,
            'confidence': min(92, 70 + (green_pct if is_healthy else disease_score * 15)),
            'description': remedy_info['description'],
            'remedies': remedy_info['remedies'],
            'pesticides': remedy_info.get('pesticides', []),
            'healthy_tips': remedy_info.get('healthy_tips', []),
            'prevention': remedy_info['prevention'],
            'is_healthy': is_healthy,
            'demo_mode': True
        }]
    except Exception:
        return None


def predict_disease(image_path):
    if load_model():
        try:
            img_array = preprocess_image(image_path)
            predictions = model.predict(img_array, verbose=0)[0]
            top_idx = np.argmax(predictions)
            label = DISEASE_CLASSES[top_idx] if top_idx < len(DISEASE_CLASSES) else f"Class_{top_idx}"
            remedy_info = get_remedy(label)
            plant_type, disease_name, is_healthy = parse_plant_disease(label)
            return [{
                'plant_type': plant_type, 'disease': disease_name,
                'confidence': round(float(predictions[top_idx]) * 100, 2),
                'description': remedy_info['description'],
                'remedies': remedy_info['remedies'],
                'pesticides': remedy_info.get('pesticides', []),
                'healthy_tips': remedy_info.get('healthy_tips', []),
                'prevention': remedy_info['prevention'],
                'is_healthy': is_healthy,
                'demo_mode': False
            }]
        except Exception as e:
            print(f"Prediction error: {e}")
    return _demo_predict(image_path)


# ============ Routes ============

@app.route('/')
def home():
    return render_template('home.html', user=session.get('username'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        if not username or not password:
            flash('Please enter username and password.', 'error')
            return redirect(request.url)
        conn = get_db()
        user = conn.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = username
            flash('Welcome back!', 'success')
            return redirect(request.args.get('next') or url_for('upload'))
        flash('Invalid username or password.', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        if len(username) < 3 or len(password) < 4:
            flash('Username (min 3) and password (min 4) required.', 'error')
            return redirect(request.url)
        conn = get_db()
        if conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone():
            conn.close()
            flash('Username already exists.', 'error')
            return redirect(request.url)
        conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
            (username, generate_password_hash(password)))
        conn.commit()
        conn.close()
        flash('Account created. Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Please select an image.', 'error')
            return redirect(request.url)
        file = request.files['file']
        if not file or file.filename == '':
            flash('Please select an image.', 'error')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            ext = file.filename.rsplit('.', 1)[1].lower()
            filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            results = predict_disease(filepath)
            if results:
                r = results[0]
                conn = get_db()
                conn.execute(
                    'INSERT INTO history (user_id, image_filename, plant_type, disease, is_healthy, confidence) VALUES (?,?,?,?,?,?)',
                    (session['user_id'], filename, r['plant_type'], r['disease'], 1 if r['is_healthy'] else 0, r.get('confidence', 0))
                )
                conn.commit()
                conn.close()
            return render_template('result.html', image_filename=filename, results=results, model_loaded=load_model())
        flash('Invalid file type. Use PNG, JPG, WEBP.', 'error')
    return render_template('upload.html', model_available=load_model())


@app.route('/history')
@login_required
def history():
    conn = get_db()
    rows = conn.execute(
        'SELECT id, image_filename, plant_type, disease, is_healthy, confidence, created_at FROM history WHERE user_id = ? ORDER BY created_at DESC LIMIT 50',
        (session['user_id'],)
    ).fetchall()
    conn.close()
    items = [dict(r) for r in rows]
    return render_template('history.html', items=items)


@app.route('/settings', methods=['GET', 'POST'])
@login_required
def settings():
    conn = get_db()
    if request.method == 'POST':
        theme = request.form.get('theme', 'dark')
        notifications = 1 if request.form.get('notifications') else 0
        conn.execute(
            'INSERT OR REPLACE INTO settings (user_id, theme, notifications) VALUES (?,?,?)',
            (session['user_id'], theme, notifications)
        )
        conn.commit()
        flash('Settings saved.', 'success')
    row = conn.execute('SELECT theme, notifications FROM settings WHERE user_id = ?', (session['user_id'],)).fetchone()
    conn.close()
    opts = {'theme': row['theme'] if row else 'dark', 'notifications': row['notifications'] if row else 1}
    return render_template('settings.html', opts=opts)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.errorhandler(413)
def too_large(e):
    flash('File too large. Max 16MB.', 'error')
    return redirect(url_for('upload'))


if __name__ == '__main__':
    print("PlantCare AI - Starting...")
    if load_model():
        print("Model loaded.")
    else:
        print("Demo mode (no model). Add mobilenetv2_best.keras for AI.")
    app.run(debug=True, host='0.0.0.0', port=5000)
