from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
import os
from io import BytesIO
import base64
from gtts import gTTS
import json
import google.generativeai as genai

from config import Config
from models.image_model import ImageModel
from utils.video_processor import VideoProcessor

# -------------------------------
# Flask Setup
# -------------------------------
app = Flask(__name__)
app.config.from_object(Config)
app.secret_key = b"M\x98\x1b\xedS\xab\xd0\xfb\xa2\xb5=\xfd\x13\xe0\x8c'p\x9c\xa5%\xdey\xe7\x89"

# Ensure upload directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'frames'), exist_ok=True)
os.makedirs('models', exist_ok=True)

# -------------------------------
# Jinja Filter for Text-to-Speech
# -------------------------------
@app.template_filter('to_speech_text')
def to_speech_text_filter(text):
    try:
        tts = gTTS(text)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        b64_audio = base64.b64encode(fp.read()).decode('utf-8')
        return f'<audio controls autoplay><source src="data:audio/mp3;base64,{b64_audio}" type="audio/mp3"></audio>'
    except Exception as e:
        return f"<p><b>Audio generation failed:</b> {e}</p>"

# -------------------------------
# Initialize Models
# -------------------------------
image_model_instance = None
video_processor_instance = None

def initialize_models():
    global image_model_instance, video_processor_instance

    # --- Image Model ---
    if os.path.exists(Config.IMAGE_MODEL_PATH):
        try:
            image_model_instance = ImageModel(Config.IMAGE_MODEL_PATH)
            print("✅ Image Model loaded successfully!")
        except Exception as e:
            print(f"ERROR: Failed to load Image Model. Details: {e}")
    else:
        print(f"⚠️ Image model not found at {Config.IMAGE_MODEL_PATH}")

    # --- Video Processor ---
    try:
        video_processor_instance = VideoProcessor(app.config['UPLOAD_FOLDER'], Config.WHISPER_API_KEY)
        print("✅ Video Processor initialized.")
    except Exception as e:
        print(f"ERROR: Failed to initialize Video Processor. Details: {e}")
        video_processor_instance = None

initialize_models()

# -------------------------------
# Gemini API Integration
# -------------------------------
genai.configure(api_key=Config.GEMINI_API_KEY)

def generate_gemini_explanation(text_input):
    """Generate verdict and reasoning using Gemini 2.0 Flash"""
    try:
        model = genai.GenerativeModel("gemini-2.0-flash")

        prompt = f"""
        Analyze the following news and determine if it is REAL or FAKE.
        Provide your reasoning and a short summary.

        News content:
        {text_input}

        Respond strictly in JSON format:
        {{
            "verdict": "Real/Fake/Unclear",
            "summary": "Short summary of the news",
            "reasoning": "Explain why it is real or fake",
            "evidence": ["Key evidence point 1", "Key evidence point 2"]
        }}
        """

        response = model.generate_content(prompt)
        text_response = response.text.strip()

        # Extract JSON from response
        json_start = text_response.find("{")
        json_end = text_response.rfind("}") + 1
        if json_start == -1 or json_end == 0:
            return {"verdict": "Unknown", "reasoning": text_response}

        json_text = text_response[json_start:json_end]
        try:
            parsed = json.loads(json_text)
            verdict = parsed.get("verdict", "Unknown")
            reasoning = parsed.get("reasoning", "No reasoning provided.")
            return {"verdict": verdict, "reasoning": reasoning}
        except json.JSONDecodeError:
            return {"verdict": "Unknown", "reasoning": text_response}

    except Exception as e:
        return {"verdict": "Unknown", "reasoning": f"Explanation generation failed: {e}"}

# -------------------------------
# Flask Routes
# -------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    # Default values for template
    context = {
        "input_type": None,
        "input_content": None,
        "media_url": None,
        "prediction": None,
        "explanation_reasoning": None
    }

    if request.method == 'POST':
        file_type = request.form.get('file_type')

        # ---------- TEXT ----------
        if file_type == 'text':
            text_input = request.form.get('text_content', '').strip()
            if not text_input:
                flash("Please enter text for analysis.")
                return redirect(request.url)

            explanation = generate_gemini_explanation(text_input)
            context.update({
                "input_type": "Text",
                "input_content": text_input,
                "prediction": explanation.get("verdict", ""),
                "explanation_reasoning": explanation.get("reasoning", "")
            })

        # ---------- FILE UPLOAD ----------
        elif 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                flash('No file selected.')
                return redirect(request.url)

            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # ---------- IMAGE ----------
            if file_type == 'image' and image_model_instance:
                prediction, confidence, _ = image_model_instance.predict(filepath)
                explanation_text = f"The image was classified as {prediction.lower()} based on visual cues and metadata context."
                context.update({
                    "input_type": "Image",
                    "media_url": url_for('uploaded_file', filename=filename),
                    "prediction": prediction,
                    "explanation_reasoning": explanation_text
                })

            # ---------- VIDEO ----------
            elif file_type == 'video' and video_processor_instance and image_model_instance:
                transcribed_text = video_processor_instance.transcribe_audio(filepath)
                explanation = generate_gemini_explanation(transcribed_text)
                context.update({
                    "input_type": "Video",
                    "media_url": url_for('uploaded_file', filename=filename),
                    "prediction": explanation.get("verdict", ""),
                    "explanation_reasoning": explanation.get("reasoning", "")
                })

        else:
            flash('Invalid file submission.')
            return redirect(request.url)

    return render_template('index.html', **context)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == '__main__':
    print("🚀 Starting Flask server at http://127.0.0.1:5000")
    app.run(debug=True)


