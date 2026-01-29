from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-V2")

# Define semantic intent anchors
ISSUE_INTENTS = {
    "payment": [
        "payment failed",
        "money deducted",
        "transaction unsuccessful",
        "amount debited but order failed"
    ],
    "authentication": [
        "unable to login",
        "otp not received",
        "password reset not working",
        "login failed"
    ],
    "bug": [
        "application crashes",
        "unexpected error",
        "feature not working",
        "system malfunction"
    ],
    "ui": [
        "button not clickable",
        "text overlap",
        "layout broken",
        "alignment issue"
    ],
    "feature": [
        "request new feature",
        "please add functionality",
        "need enhancement",
        "feature request",
        "please add dark mode",
        "add darkmode option",
        "dark mode for better visibility",
        "accessibility improvement",
        "ui accessibility feature",
        "feature request",
        "new feature suggestion"
    ]
}

# Priority mapping
PRIORITY_MAP = {
    "payment": "high",
    "authentication": "high",
    "bug": "medium",
    "ui": "low",
    "feature": "low"
}

# Precompute intent embeddings
intent_embeddings = {}

for intent, examples in ISSUE_INTENTS.items():
    emb = model.encode(examples, normalize_embeddings=True)
    intent_embeddings[intent] = emb.mean(axis=0)


def split_sentences(text):
    text = text.lower()

    # Normalize connectors
    text = text.replace("&", " and ")

    # Split on sentence endings OR conjunctions
    sentences = re.split(
        r'[.!?]+|,\s+and\s+|\s+and\s+',
        text
    )

    return [s.strip() for s in sentences if len(s.strip()) > 5]



def classify_issue(ticket_text):
    ticket_emb = model.encode(
        [ticket_text],
        normalize_embeddings=True
    )

    scores = {}

    for intent, emb in intent_embeddings.items():
        similarity = cosine_similarity(ticket_emb, [emb])[0][0]
        scores[intent] = similarity

    best_intent = max(scores, key=scores.get)
    confidence = scores[best_intent]

    return best_intent, confidence


def classify_multi_intent(ticket_text):
    sentences = split_sentences(ticket_text)

    results = []

    PRIMARY_THRESHOLD = 0.45
    SECONDARY_THRESHOLD = 0.15

    for sent in sentences:
        issue, confidence = classify_issue(sent)

        print(f"[DEBUG] '{sent}' → {issue} ({confidence:.2f})")

        if confidence >= SECONDARY_THRESHOLD:
            results.append({
                "sentence": sent,
                "issue_type": issue,
                "priority": PRIORITY_MAP.get(issue, "low"),
                "confidence": round(float(confidence), 2)
            })

    return results




PRIORITY_RANK = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1
}

def triage_ticket(ticket_text):
    detected_issues = classify_multi_intent(ticket_text)

    if not detected_issues:
        return {
            "detected_issues": [],
            "overall_priority": "manual_review"
        }

    overall_priority = max(
        detected_issues,
        key=lambda x: PRIORITY_RANK[x["priority"]]
    )["priority"]

    return {
        "detected_issues": detected_issues,
        "overall_priority": overall_priority
    }


if __name__ == "__main__":
    while True:
        text = input("\nEnter support ticket (or 'exit'): ")
        if text.lower() == "exit":
            break

        result = triage_ticket(text)
        print(result)

