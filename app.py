import os
import json
import time
from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Konfigurasi model dengan safety settings dan generation config
generation_config = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 2048,
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

model = genai.GenerativeModel(
    'gemini-2.0-flash-exp',
    generation_config=generation_config,
    safety_settings=safety_settings
)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "secret-key")

KNOWLEDGE_FILE = "knowledge.json"
LAST_REQUEST_TIME = 0
MIN_REQUEST_INTERVAL = 2  # Minimum 2 detik antara request

def load_knowledge():
    if os.path.exists(KNOWLEDGE_FILE):
        with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"base_knowledge": "", "link_knowledge": []}

def save_knowledge(data):
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

@app.route("/", methods=["GET"])
def home():
    return redirect(url_for("chat"))

@app.route("/chat", methods=["GET", "POST"])
def chat():
    global LAST_REQUEST_TIME
    
    if "history" not in session:
        session["history"] = []
    knowledge = load_knowledge()
    error = None
    
    if request.method == "POST":
        user_message = request.form.get("message", "")
        
        # Rate limiting - tunggu jika terlalu cepat
        current_time = time.time()
        time_since_last = current_time - LAST_REQUEST_TIME
        if time_since_last < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - time_since_last)
        
        # Gabungkan knowledge + history + pesan user
        prompt = ""
        if knowledge.get("base_knowledge"):
            prompt += f"{knowledge['base_knowledge']}\n\n"
        if knowledge.get("link_knowledge"):
            prompt += f"Referensi: {', '.join(knowledge['link_knowledge'])}\n\n"
        
        # Batasi history hanya 5 percakapan terakhir untuk menghemat token
        recent_history = session["history"][-5:] if len(session["history"]) > 5 else session["history"]
        for h in recent_history:
            prompt += f"User: {h['user']}\nBot: {h['bot']}\n"
        
        prompt += f"User: {user_message}\nBot:"

        # Retry logic dengan exponential backoff
        max_retries = 3
        retry_delay = 1
        
        for attempt in range(max_retries):
            try:
                response = model.generate_content(prompt)
                bot_message = response.text.strip()
                LAST_REQUEST_TIME = time.time()
                break
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "Resource exhausted" in error_msg:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue
                    else:
                        bot_message = ""
                        error = "⚠️ Maaf, sistem sedang sibuk. Quota API telah tercapai. Silakan tunggu beberapa saat atau coba lagi nanti."
                else:
                    bot_message = ""
                    error = f"Error: {error_msg}"
                break
        
        # Simpan ke history
        if bot_message or error:
            session["history"].append({"user": user_message, "bot": bot_message if bot_message else "Maaf, terjadi kesalahan."})
            session.modified = True

    return render_template("chat.html", history=session.get("history", []), error=error)

@app.route("/settings", methods=["GET", "POST"])
def settings():
    knowledge = load_knowledge()
    if request.method == "POST":
        base_knowledge = request.form.get("base_knowledge", "")
        link_knowledge = request.form.get("link_knowledge", "")
        links = [l.strip() for l in link_knowledge.splitlines() if l.strip()]
        knowledge = {
            "base_knowledge": base_knowledge,
            "link_knowledge": links
        }
        save_knowledge(knowledge)
        return redirect(url_for("settings"))
    return render_template("settings.html", knowledge=knowledge)

@app.route("/reset", methods=["POST"])
def reset():
    session.pop("history", None)
    return redirect(url_for("chat"))

if __name__ == "__main__":
    app.run(debug=True , port=5100)