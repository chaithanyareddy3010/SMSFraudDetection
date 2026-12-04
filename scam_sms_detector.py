"""
Scam SMS Detector - an end-to-end NLP project
==============================================
Problem : Millions of people (especially elderly and first-time smartphone
          users) lose money to fraudulent SMS/WhatsApp messages - fake KYC
          updates, lottery wins, UPI refund tricks, fake job offers.
Solution: An NLP model that reads a message, decides if it's a SCAM or SAFE,
          gives a confidence score, and explains WHICH words made it suspicious.

Pipeline: Raw text -> Cleaning -> Tokenization -> Stopword removal -> Stemming
          -> TF-IDF features (word n-grams) -> Logistic Regression
          -> Evaluation -> Explanation -> Save model -> Interactive use

Requirements: pip install scikit-learn joblib
Run:          python scam_sms_detector.py
"""

import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---------------------------------------------------------------------------
# 1. DATASET  (1 = scam, 0 = safe)
#    Small built-in dataset so the project runs offline. You can extend it
#    with the public "SMS Spam Collection" dataset from UCI for better accuracy.
# ---------------------------------------------------------------------------
DATA = [
    # ---- SCAM messages ----
    ("Dear customer your KYC is pending, your account will be blocked today. Update now at http://bit.ly/kyc-upd", 1),
    ("Congratulations! You have won Rs 25,00,000 in KBC lottery. Call 9876543210 to claim your prize", 1),
    ("Your electricity connection will be disconnected tonight at 9.30 pm. Contact officer immediately 8899776655", 1),
    ("URGENT: Your SBI account has been suspended. Click the link to verify your PAN card details", 1),
    ("You have received a refund of Rs 4999. Enter your UPI PIN to receive the money", 1),
    ("Work from home job! Earn Rs 5000 daily by liking YouTube videos. WhatsApp now", 1),
    ("Your parcel is on hold due to incomplete address. Pay Rs 25 fee here to redeliver: http://indpost-track.co", 1),
    ("Dear user your Paytm wallet KYC expired. Call our customer care 7766554433 to avoid blocking", 1),
    ("Free iPhone 15 for first 100 customers! Click here to claim your gift now", 1),
    ("Your credit card reward points worth Rs 7,850 expire today. Redeem now by sharing OTP", 1),
    ("Congratulations you are selected for a loan of 5 lakh without documents. Pay processing fee to apply", 1),
    ("Your Aadhaar is linked to illegal activity. Police case filed. Call CBI officer immediately", 1),
    ("Earn money online fast, invest 1000 get 10000 in 24 hours guaranteed returns", 1),
    ("Your Netflix subscription has expired, update payment details here http://netflx-renew.com", 1),
    ("Winner! Your mobile number has been selected for a cash prize. Send your bank details to claim", 1),
    ("Hi mom, I lost my phone, this is my new number. Please send 20000 urgently, I will explain later", 1),
    ("Your income tax refund of Rs 15,490 is approved. Click link and enter card details to receive", 1),
    ("Act now! Limited offer, claim your free recharge of Rs 999 by clicking this link", 1),
    ("Dear customer, your account will be blocked within 24 hours. Share the OTP sent to you to verify", 1),
    ("You have been shortlisted for Amazon part time job, salary 30000 per week, register with fee 500", 1),
    ("Your SIM card will be deactivated today. Call 9988776655 and update your eKYC immediately", 1),
    ("Gift card worth Rs 10000 waiting for you. Verify your identity by entering your password here", 1),
    ("Lucky draw winner! Claim your car prize by paying registration charges now", 1),
    ("Alert: unusual login on your bank account. Confirm your PIN and CVV at this link to secure it", 1),
    ("Get instant loan approved in 5 minutes, no CIBIL check, download app and share contacts", 1),
    ("Your FASTag KYC is incomplete. Update immediately or it will be blacklisted, click here", 1),
    ("Customs has seized your international parcel. Pay clearance charges urgently to release it", 1),
    ("Crypto investment opportunity, double your money in 7 days, join our telegram group", 1),
    ("Your gas connection subsidy is pending, send Aadhaar and bank account number to receive", 1),
    ("Final notice: your PAN will be deactivated. Click the link to update details now", 1),

    # ---- SAFE messages ----
    ("Hey, are we still meeting for lunch tomorrow at 1?", 0),
    ("Your OTP for login is 482910. Do not share it with anyone. -HDFC Bank", 0),
    ("Mom, I reached college safely. Will call you in the evening", 0),
    ("Rs 450 debited from your account for Swiggy order. Avl bal Rs 12,340", 0),
    ("The project meeting has been moved to 3 pm in room 204", 0),
    ("Happy birthday! Have a wonderful year ahead", 0),
    ("Your order #45821 has been shipped and will arrive by Friday", 0),
    ("Can you send me the notes for the computer networks lecture?", 0),
    ("Reminder: your dentist appointment is on Monday at 10 am", 0),
    ("Thanks for the help yesterday, really appreciate it", 0),
    ("Cricket match this Sunday at the ground near college, are you in?", 0),
    ("Your electricity bill of Rs 1,230 is generated. Due date 15 Dec. Pay via official BESCOM app", 0),
    ("Please pick up milk and bread on your way home", 0),
    ("Class is cancelled today, the professor is on leave", 0),
    ("Your Uber is arriving in 3 minutes. Driver Ravi, KA 01 AB 1234", 0),
    ("Salary of Rs 45,000 credited to your account on 01 Dec", 0),
    ("Let's play chess online tonight after dinner", 0),
    ("Your train ticket PNR 4521367890 is confirmed. Coach S4 seat 32", 0),
    ("I'll be 10 minutes late, stuck in traffic", 0),
    ("Library books are due on 10 December, please return or renew", 0),
    ("Good morning! Did you finish the assignment?", 0),
    ("Your Amazon refund of Rs 799 has been processed to your original payment method", 0),
    ("Dinner at grandma's place on Saturday, everyone is coming", 0),
    ("IEEE branch meeting on Thursday at 4 pm, please bring your laptops", 0),
    ("Recharge of Rs 299 successful. Validity 28 days. Thank you for using Jio", 0),
    ("Can you call me when you're free? Need to discuss the trip plan", 0),
    ("Your exam hall ticket is available on the university portal", 0),
    ("Doctor said the reports are normal, nothing to worry about", 0),
    ("Movie tickets booked for 7 pm show, see you at the mall", 0),
    ("Water supply will be interrupted tomorrow 10 am to 2 pm for maintenance - BWSSB", 0),
    ("Dear customer, Happy Diwali! Warm wishes from SBI.", 0),
    ("Dear valued customer, wishing you and your family a joyful Diwali. Regards, HDFC Bank", 0),
    ("Dear user, Happy Holi! Celebrate safely. - ICICI Bank", 0),
    ("Dear customer, Eid Mubarak from Axis Bank. Wishing you peace and prosperity.", 0),
    ("Dear customer, Merry Christmas and a Happy New Year! - SBI", 0),
    ("Dear patron, Happy Pongal and Makar Sankranti! Warm regards, HDFC Bank", 0),
    ("Dear customer, Happy Independence Day! Proud to serve you. - Axis Bank", 0),
    ("Dear customer, Happy Navratri and Dussehra! Best wishes from ICICI Bank", 0),
    ("Dear member, thank you for banking with SBI. Have a great weekend!", 0),
    ("Dear customer, your monthly e-statement for HDFC Bank is ready in the official app.", 0),
    ("Dear customer, ICICI Bank branches will remain closed tomorrow on account of Ganesh Chaturthi.", 0),
    ("Dear customer, Axis Bank wishes you a prosperous Onam!", 0),
    ("Happy New Year! Wishing you health and happiness from all of us at SBI.", 0),
    ("Dear friend, Happy Diwali! Hope you have a wonderful celebration with your family.", 0),
]

# ---------------------------------------------------------------------------
# 2. NLP PREPROCESSING (written from scratch - no external downloads)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "for", "with", "and", "or", "it", "this", "that", "i", "you",
    "your", "we", "me", "my", "our", "he", "she", "they", "will", "by", "from",
    "as", "have", "has", "do", "did", "so", "if", "but", "am", "can", "please",
}


def simple_stem(word):
    """A light suffix-stripping stemmer (claimed -> claim, blocking -> block)."""
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def preprocess(text):
    """Clean and normalise a message, turning risky patterns into tokens."""
    text = text.lower()
    # Replace patterns with meaningful placeholder tokens (feature engineering)
    text = re.sub(r"http\S+|www\.\S+|\S+\.(com|co|in|ly)\S*", " urltoken ", text)
    text = re.sub(r"\b\d{10}\b", " phonetoken ", text)               # phone numbers
    text = re.sub(r"(rs\.?|₹|inr)\s?[\d,]+", " moneytoken ", text)    # money amounts
    text = re.sub(r"\d+", " numtoken ", text)                          # other numbers
    text = re.sub(r"[^a-z\s]", " ", text)                              # punctuation
    tokens = text.split()                                              # tokenization
    tokens = [simple_stem(t) for t in tokens if t not in STOPWORDS]    # stopwords + stem
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 3. TRAINING + EVALUATION
# ---------------------------------------------------------------------------
def train_model():
    texts = [preprocess(t) for t, _ in DATA]
    labels = [label for _, label in DATA]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(C=10, max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("=" * 60)
    print("MODEL EVALUATION (on unseen test messages)")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, preds):.2%}\n")
    print(classification_report(y_test, preds, target_names=["SAFE", "SCAM"], zero_division=0))
    print("Confusion matrix [rows = actual SAFE/SCAM, cols = predicted]:")
    print(confusion_matrix(y_test, preds), "\n")

    # Retrain on ALL data for the final model, then save it
    model.fit(texts, labels)
    joblib.dump(model, "scam_detector.joblib")
    print("Model saved to scam_detector.joblib\n")
    return model


# ---------------------------------------------------------------------------
# 4. PREDICTION + EXPLANATION
# ---------------------------------------------------------------------------
RISK_WORD_RE = re.compile(
    r"\b(?:otp|pin|cvv|kyc|click\w*|call\w*|pay\w*|fees?|verif\w*|updat\w*|urgent\w*|block\w*|prizes?|claim\w*|refund\w*)\b"
)


def has_risk_signal(message):
    """Return True if message contains a link, phone, money amount, or risk keyword."""
    lower = message.lower()
    if re.search(r"http\S+|www\.\S+|\S+\.(com|co|in|ly)\S*", lower):
        return True
    if re.search(r"\b\d{10}\b", lower):
        return True
    if re.search(r"(rs\.?|₹|inr)\s?[\d,]+", lower):
        return True
    return bool(RISK_WORD_RE.search(lower))


def explain(model, clean_text, top_n=4):
    """Return the words that pushed the message most toward 'scam'."""
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    features = vec.transform([clean_text])
    names = vec.get_feature_names_out()
    contributions = [
        (names[i], features[0, i] * clf.coef_[0][i]) for i in features.nonzero()[1]
    ]
    contributions.sort(key=lambda x: x[1], reverse=True)
    return [w for w, c in contributions[:top_n] if c > 0]


def check_message(model, message):
    clean = preprocess(message)
    scam_prob = model.predict_proba([clean])[0][1]
    if not has_risk_signal(message):
        scam_prob = min(scam_prob, 0.30)

    if scam_prob >= 0.7:
        verdict = "🚨 SCAM - Do NOT click links, call numbers, or share OTP/PIN."
    elif scam_prob >= 0.4:
        verdict = "⚠️  SUSPICIOUS - Verify with the official source before acting."
    else:
        verdict = "✅ LOOKS SAFE"

    print(f"\nMessage : {message}")
    print(f"Verdict : {verdict}")
    print(f"Scam probability: {scam_prob:.0%}")
    reasons = explain(model, clean)
    if reasons and scam_prob >= 0.4:
        readable = [r.replace("urltoken", "<link>").replace("phonetoken", "<phone no.>")
                     .replace("moneytoken", "<money amount>").replace("numtoken", "<number>")
                    for r in reasons]
        print(f"Red flags: {', '.join(readable)}")


# ---------------------------------------------------------------------------
# 5. MAIN - train, demo, then interactive mode
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = train_model()

    print("=" * 60)
    print("DEMO ON NEW MESSAGES")
    print("=" * 60)
    demo = [
        "Your bank account is blocked, update KYC immediately at http://sbi-kyc.in",
        "Are you coming to the cricket practice this evening?",
        "Congratulations! You won a free gift, call 9123456789 to claim now",
        "Rs 200 debited for your Zomato order. Avl bal Rs 5,100",
    ]
    for msg in demo:
        check_message(model, msg)

    print("\n" + "=" * 60)
    print("Try it yourself! Paste any SMS (type 'quit' to exit)")
    print("=" * 60)
    while True:
        try:
            user_msg = input("\nEnter message: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_msg.lower() in ("quit", "exit", "q"):
            break
        if user_msg:
            check_message(model, user_msg)
    print("Stay safe! 👋")
