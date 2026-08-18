from flask import Flask, render_template, request, jsonify
import base64
import difflib
import math
from io import BytesIO

import joblib
import pandas as pd
import torch
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from gtts import gTTS
from sentence_transformers import SentenceTransformer, util

from weather import get_weather_anywhere

app = Flask(__name__, static_folder="static", template_folder="templates")
load_dotenv()

LANGUAGE_CODES = {
    "English": "en",
    "తెలుగు": "te",
    "हिन्दी": "hi",
}

LOCALIZED_MESSAGES = {
    "missing_location": {
        "en": "Please enter a village, city, PIN code, or coordinates.",
        "te": "దయచేసి గ్రామం, నగరం, పిన్ కోడ్ లేదా కోఆర్డినేట్లు నమోదు చేయండి.",
        "hi": "कृपया गांव, शहर, पिन कोड या निर्देशांक दर्ज करें।",
    },
    "weather_connection_issue": {
        "en": "Weather details are temporarily unavailable due to a connection issue. Please try again.",
        "te": "కనెక్షన్ సమస్య వల్ల వాతావరణ వివరాలు తాత్కాలికంగా అందుబాటులో లేవు. దయచేసి మళ్లీ ప్రయత్నించండి.",
        "hi": "कनेक्शन समस्या के कारण मौसम की जानकारी फिलहाल उपलब्ध नहीं है। कृपया फिर से प्रयास करें।",
    },
    "missing_question": {
        "en": "Please enter your scheme question.",
        "te": "దయచేసి మీ పథకం ప్రశ్నను నమోదు చేయండి.",
        "hi": "कृपया अपनी योजना से जुड़ा प्रश्न दर्ज करें।",
    },
    "scheme_connection_issue": {
        "en": "Scheme information is temporarily unavailable due to a connection issue. Please try again.",
        "te": "కనెక్షన్ సమస్య వల్ల పథకం సమాచారం తాత్కాలికంగా అందుబాటులో లేదు. దయచేసి మళ్లీ ప్రయత్నించండి.",
        "hi": "कनेक्शन समस्या के कारण योजना जानकारी फिलहाल उपलब्ध नहीं है। कृपया फिर से प्रयास करें।",
    },
    "missing_crop_area": {
        "en": "Please provide both crop name and field area.",
        "te": "దయచేసి పంట పేరు మరియు పొలం విస్తీర్ణం రెండింటినీ నమోదు చేయండి.",
        "hi": "कृपया फसल का नाम और खेत का क्षेत्रफल दोनों दर्ज करें।",
    },
    "pest_not_found": {
        "en": "No pest management data was found for the selected crop.",
        "te": "ఎంచుకున్న పంటకు సంబంధించిన పురుగు నిర్వహణ సమాచారం దొరకలేదు.",
        "hi": "चयनित फसल के लिए कीट प्रबंधन की जानकारी नहीं मिली।",
    },
    "pest_connection_issue": {
        "en": "Pest management details are temporarily unavailable due to a connection issue. Please try again.",
        "te": "కనెక్షన్ సమస్య వల్ల పురుగు నిర్వహణ వివరాలు తాత్కాలికంగా అందుబాటులో లేవు. దయచేసి మళ్లీ ప్రయత్నించండి.",
        "hi": "कनेक्शन समस्या के कारण कीट प्रबंधन विवरण फिलहाल उपलब्ध नहीं हैं। कृपया फिर से प्रयास करें।",
    },
    "general_error": {
        "en": "Something went wrong. Please try again.",
        "te": "ఏదో తప్పు జరిగింది. దయచేసి మళ్లీ ప్రయత్నించండి.",
        "hi": "कुछ गलत हो गया। कृपया फिर से प्रयास करें।",
    },
}

# Load models and data
crop_model = joblib.load("crop_model (1).pkl")
le = joblib.load("label_encoder (1).pkl")
scheme_df = pd.read_csv("gov_schemes_dataset.csv")
scheme_df["context"] = scheme_df[
    ["Scheme Name", "Description", "Eligibility", "Benefits"]
].astype(str).agg(" ".join, axis=1)
pest_df = pd.read_csv("pest_db.csv")
scheme_model = None
scheme_embeddings = None


def get_lang_code(lang_label):
    return LANGUAGE_CODES.get(lang_label, "te")


def localize_message(key, lang_label):
    lang_code = get_lang_code(lang_label)
    return LOCALIZED_MESSAGES.get(key, LOCALIZED_MESSAGES["general_error"]).get(
        lang_code, LOCALIZED_MESSAGES["general_error"]["en"]
    )


def safe_translate(text, target_lang, source_lang="auto"):
    if not text or target_lang == "en":
        return text
    try:
        return GoogleTranslator(
            source=source_lang, target=target_lang, timeout=10
        ).translate(text)
    except Exception:
        return text


def text_to_speech(text, lang="en"):
    try:
        tts = gTTS(text=text, lang=lang, timeout=10)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return base64.b64encode(fp.read()).decode()
    except Exception:
        return None


def is_valid_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_scheme_resources():
    global scheme_model, scheme_embeddings
    if scheme_model is not None and scheme_embeddings is not None:
        return scheme_model, scheme_embeddings

    try:
        scheme_model = SentenceTransformer("paraphrase-MiniLM-L6-v2", local_files_only=True)
        scheme_embeddings = scheme_model.encode(
            scheme_df["context"].tolist(), convert_to_tensor=True
        )
    except Exception:
        scheme_model = None
        scheme_embeddings = None

    return scheme_model, scheme_embeddings


def get_best_scheme_description(question_text):
    model, embeddings = load_scheme_resources()
    if model is not None and embeddings is not None:
        q_embedding = model.encode(question_text, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(q_embedding, embeddings)[0]
        best_idx = torch.argmax(similarities).item()
        return scheme_df.iloc[best_idx]["Description"]

    lowered_question = question_text.lower()
    question_tokens = set(lowered_question.split())
    best_idx = 0
    best_score = -1.0

    for idx, row in scheme_df.iterrows():
        context = row["context"].lower()
        context_tokens = set(context.split())
        overlap_score = len(question_tokens & context_tokens)
        ratio_score = difflib.SequenceMatcher(None, lowered_question, context).ratio()
        score = overlap_score + ratio_score
        if score > best_score:
            best_score = score
            best_idx = idx

    return scheme_df.iloc[best_idx]["Description"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/get_weather", methods=["POST"])
def get_weather_api():
    data = request.get_json(silent=True) or {}
    location = (data.get("location") or "").strip()
    lang = data.get("lang", "తెలుగు")
    if not location:
        return jsonify({"error": localize_message("missing_location", lang)})

    try:
        report_en = get_weather_anywhere(location)
        lang_code = get_lang_code(lang)
        report = safe_translate(report_en, lang_code, source_lang="en")
        audio = text_to_speech(report, lang_code)
        return jsonify({"report": report, "audio": audio})
    except Exception:
        return jsonify({"error": localize_message("weather_connection_issue", lang)})


@app.route("/crop_recommendation", methods=["POST"])
def crop_recommendation():
    data = request.get_json(silent=True) or {}
    try:
        features = [[
            data.get("N", 0),
            data.get("P", 0),
            data.get("K", 0),
            data.get("temperature", 0.0),
            data.get("humidity", 0.0),
            data.get("ph", 7.0),
            data.get("rainfall", 0.0),
        ]]
        prediction = crop_model.predict(features)[0]
        crop = le.inverse_transform([prediction])[0]
        lang = data.get("lang", "తెలుగు")
        lang_code = get_lang_code(lang)
        message = safe_translate(f"Recommended crop: {crop}", lang_code, source_lang="en")
        audio = text_to_speech(message, lang_code)
        return jsonify({"recommendation": message, "audio": audio})
    except Exception:
        lang = data.get("lang", "తెలుగు")
        return jsonify({"error": localize_message("general_error", lang)})


@app.route("/get_scheme", methods=["POST"])
def get_scheme():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    lang = data.get("lang", "తెలుగు")
    if not question:
        return jsonify({"error": localize_message("missing_question", lang)})

    try:
        question_en = safe_translate(question, "en", source_lang="auto") or question
        answer_en = get_best_scheme_description(question_en)
        lang_code = get_lang_code(lang)
        answer_native = safe_translate(answer_en, lang_code, source_lang="en")
        audio = text_to_speech(answer_native, lang_code)
        return jsonify({"answer": answer_native, "audio": audio})
    except Exception:
        return jsonify({"error": localize_message("scheme_connection_issue", lang)})


@app.route("/pest_management", methods=["POST"])
def pest_management():
    data = request.get_json(silent=True) or {}
    crop = (data.get("crop") or "").strip()
    area = data.get("area", 0.0)
    lang = data.get("lang", "తెలుగు")
    if not crop or not is_valid_number(area) or area <= 0:
        return jsonify({"error": localize_message("missing_crop_area", lang)})

    filtered = pest_df[pest_df["Crop"].str.lower() == crop.lower()].copy()
    if filtered.empty:
        return jsonify({"error": localize_message("pest_not_found", lang)})

    filtered["Total_Dose"] = filtered.apply(
        lambda row: round(row["Dose_per_ha"] * area, 2) if pd.notnull(row["Dose_per_ha"]) else None,
        axis=1,
    )

    lang_code = get_lang_code(lang)
    try:
        results = []
        for _, row in filtered.iterrows():
            english_text = (
                f"For {row['Crop']} affected by {row['Pest_Disease']}, use {row['Pesticide']}. "
                f"Required dose: {row['Total_Dose']} {row['Unit']}. Note: {row['Notes']}"
            )
            final_text = safe_translate(english_text, lang_code, source_lang="en")
            audio = text_to_speech(final_text, lang_code)
            results.append({"text": final_text, "audio": audio})
        return jsonify({"results": results})
    except Exception:
        return jsonify({"error": localize_message("pest_connection_issue", lang)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)