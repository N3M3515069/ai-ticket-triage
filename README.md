# AI-Powered SaaS Support Ticket Triage

This project implements a zero-shot, semantic NLP system to automatically
classify and prioritize customer support tickets for SaaS platforms.

The system works without any labeled dataset or model training and is designed
to handle real-world, multi-intent user complaints.

---

## 🚀 Features

- Semantic ticket classification using sentence embeddings
- Multi-intent detection (one ticket can contain multiple issues)
- Priority assignment based on business logic
- Zero-shot approach (no training data required)
- Confidence-based filtering for noisy inputs

---

## 🧠 How It Works (High Level)

1. User ticket text is split into meaningful sentences
2. Each sentence is converted into a semantic embedding
3. Embeddings are compared against predefined intent anchors
4. Multiple issue types can be detected in a single ticket
5. Overall priority is determined by the most severe issue

---

## 🛠 Tech Stack

- Python
- sentence-transformers (`all-MiniLM-L6-V2`)
- scikit-learn
- Regular expressions (for sentence splitting)

---

## ▶️ How to Run

```bash
# activate virtual environment
venv\Scripts\activate

# run the program
python main.py
