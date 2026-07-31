"""
NLP Chatbot with Sentiment Analysis
Rule-based chatbot + VADER sentiment analysis + Flask UI
"""

from flask import Flask, render_template, request, jsonify
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
import random

nltk.download("vader_lexicon", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

app = Flask(__name__)
sia = SentimentIntensityAnalyzer()

# ── Knowledge Base ──────────────────────────────────────────
RESPONSES = {
    "greeting": [
        "Hey! How can I help you?",
        "Hi there! What's on your mind?",
        "Hello! Ask me anything.",
    ],
    "farewell": [
        "Goodbye! Have a great day.",
        "See you later!",
        "Take care!",
    ],
    "thanks": [
        "You're welcome!",
        "Happy to help!",
        "No problem at all.",
    ],
    "name": [
        "I'm a simple NLP chatbot built with Python and NLTK.",
        "You can call me ChatBot.",
    ],
    "help": [
        "I can chat with you and analyze the sentiment of your messages. Just type anything!",
        "Try asking me something or just tell me how you feel.",
    ],
    "positive": [
        "That's great to hear!",
        "Glad you're feeling good!",
        "Awesome! Keep that energy up.",
    ],
    "negative": [
        "I'm sorry to hear that. Hope things get better soon.",
        "That sounds tough. I'm here if you want to talk.",
        "I hope your day improves!",
    ],
    "neutral": [
        "Interesting. Tell me more.",
        "I see. What else is on your mind?",
        "Got it. Anything else?",
    ],
    "default": [
        "I'm not sure I understand. Can you rephrase that?",
        "Hmm, I don't have an answer for that yet.",
        "That's beyond my knowledge right now!",
    ],
}

KEYWORDS = {
    "greeting": ["hello", "hi", "hey", "howdy", "greetings", "sup", "what's up"],
    "farewell": ["bye", "goodbye", "see you", "later", "farewell", "exit", "quit"],
    "thanks":   ["thanks", "thank", "appreciate", "grateful", "cheers"],
    "name":     ["name", "who are you", "what are you", "introduce"],
    "help":     ["help", "assist", "support", "what can you do", "capabilities"],
}

def get_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        return "positive", scores
    elif compound <= -0.05:
        return "negative", scores
    else:
        return "neutral", scores

def get_intent(text):
    text_lower = text.lower()
    tokens = set(word_tokenize(text_lower)) - set(stopwords.words("english")) - set(string.punctuation)
    for intent, keywords in KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return intent
    return None

def chatbot_reply(user_input):
    sentiment, scores = get_sentiment(user_input)
    intent = get_intent(user_input)

    if intent and intent in RESPONSES:
        reply = random.choice(RESPONSES[intent])
    elif sentiment == "positive":
        reply = random.choice(RESPONSES["positive"])
    elif sentiment == "negative":
        reply = random.choice(RESPONSES["negative"])
    else:
        reply = random.choice(RESPONSES["default"])

    return {
        "reply": reply,
        "sentiment": sentiment,
        "scores": {
            "positive": round(scores["pos"], 3),
            "negative": round(scores["neg"], 3),
            "neutral":  round(scores["neu"], 3),
            "compound": round(scores["compound"], 3),
        }
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_input = data.get("message", "").strip()
    if not user_input:
        return jsonify({"reply": "Please type something!", "sentiment": "neutral", "scores": {}})
    result = chatbot_reply(user_input)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)