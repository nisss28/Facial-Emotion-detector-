from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Emotion labels
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Load face cascade classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# For reliability on systems without a compatible TensorFlow install,
# don't import TensorFlow here. If you have a pre-trained Keras model
# named `emotion_model.h5` and a compatible TensorFlow, you can
# uncomment the code below and restart the server after installing TF.
# For now we always use the dummy/random predictor unless you explicitly
# provide and load a model yourself.
emotion_model = None

def create_dummy_predictions():
    # returns a random distribution over emotions
    preds = np.random.dirichlet(np.ones(len(EMOTIONS))).tolist()
    return preds

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_emotion():
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image
        file_content = file.read()
        nparr = np.frombuffer(file_content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Detect faces
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            return jsonify({'faces': []}), 200
        
        results = []
        
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = gray[y:y+h, x:x+w]
            
            # Resize to model input size
            try:
                face_resized = cv2.resize(face_roi, (48, 48))
            except Exception:
                face_resized = cv2.resize(face_roi, (48, 48), interpolation=cv2.INTER_AREA)
            face_normalized = face_resized / 255.0
            face_input = face_normalized.reshape(1, 48, 48, 1)
            
            # Predict emotions
            if emotion_model is not None:
                preds = emotion_model.predict(face_input, verbose=0)[0].tolist()
            else:
                preds = create_dummy_predictions()
            
            # Sort emotions by confidence
            emotions = []
            for i, emotion in enumerate(EMOTIONS):
                emotions.append({
                    'emotion': emotion,
                    'confidence': float(preds[i])
                })
            
            emotions.sort(key=lambda x: x['confidence'], reverse=True)
            
            results.append({
                'emotions': emotions,
                'face_location': {
                    'x': int(x),
                    'y': int(y),
                    'width': int(w),
                    'height': int(h)
                }
            })
        
        return jsonify({'faces': results}), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/upload_model', methods=['POST'])
def upload_model():
    """Upload a Keras .h5 model file named emotion_model.h5 and load it."""
    global emotion_model
    try:
        if 'model' not in request.files:
            return jsonify({'error': 'No model file provided (use form field name "model")'}), 400

        file = request.files['model']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        filename = secure_filename(file.filename)
        save_path = os.path.join(app.root_path, 'emotion_model.h5')
        file.save(save_path)

        # Try to load using TensorFlow Keras
        try:
            import tensorflow as tf
            from tensorflow.keras.models import load_model
            loaded = load_model(save_path)
            emotion_model = loaded
            return jsonify({'status': 'model uploaded and loaded successfully'}), 200
        except Exception as e:
            # keep existing model (possibly None) and report error
            return jsonify({'error': 'Model saved but failed to load: ' + str(e)}), 500

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 5MB'}), 413

if __name__ == '__main__':
    print('Starting Facial Emotion Detection Server...')
    print('Open http://localhost:5000 in your browser')
    app.run(debug=True, host='0.0.0.0', port=5000)
