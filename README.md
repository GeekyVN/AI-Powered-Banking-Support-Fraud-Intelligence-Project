<div align="center">

# 🏦 AI-Powered Banking Support & Fraud Intelligence System

### NLP + RAG copilot that classifies customer queries, drafts grounded replies and flags fraud risk

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)
![Gemini](https://img.shields.io/badge/Gemini-LLM-8E75B2?logo=googlegemini&logoColor=white)
![License](https://img.shields.io/badge/License-Educational-green)

**GUVI × HCL Capstone Project**

[🚀 Live Demo](https://your-app-name.streamlit.app) · [📓 Notebook](notebook/) · [🐛 Report Issue](../../issues)

</div>

---

## 📑 Table of Contents
- [Project Overview](#-project-overview)
- [Business Use Cases](#-business-use-cases)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Gemini API Key (Optional)](#-gemini-api-key-optional)
- [Running the App](#-running-the-app)
- [Demo Walkthrough](#-demo-walkthrough)
- [How the Risk Score Works](#-how-the-risk-score-works)
- [Model Evaluation](#-model-evaluation)
- [Deployment on Streamlit Cloud](#-deployment-on-streamlit-cloud)
- [Limitations & Honest Notes](#-limitations--honest-notes)
- [Future Improvements](#-future-improvements)
- [Screenshots](#-screenshots)
- [Author](#-author)

---

## 📖 Project Overview

Bank support agents handle hundreds of messages a day, from "I see a transaction I didn't make" to "why was my KYC rejected?". Reading, classifying, checking policy and writing a safe reply for each one is slow, and a missed fraud message is expensive.

This project is a **support copilot** for the agent. For every customer message it:

1. Detects the **intent** (Fraud/Unauthorized, Loan, KYC, Account Access)
2. Detects the customer's **mood and urgency**
3. **Retrieves** the most relevant bank policy sections and the most similar past tickets (RAG)
4. **Drafts a grounded reply** with an LLM (Gemini), or an offline reply if the LLM is unavailable
5. Rates the **risk (High / Medium / Low)** and suggests the next **action**
6. Shows everything in a chat-style **Streamlit dashboard** where the agent can edit and send the reply

> ⚠️ Built on **synthetic data** for a capstone. Suggested actions are meant for **agent review**, not automatic execution.

---

## 💼 Business Use Cases

| Stakeholder | How the system helps |
|---|---|
| 🎧 **Support agents** | Faster first response, ready-to-edit drafts grounded in policy |
| 🛡️ **Fraud team** | Urgent fraud messages are flagged High risk and escalated immediately |
| 📋 **Compliance** | Replies cite the policy documents they were built from |
| 📈 **Support managers** | Session summary of High / Medium / Low cases |

---

## ✨ Key Features

- 🧠 **Intent classification**: TF-IDF (1-2 grams) + Logistic Regression
- 💬 **Sentiment & urgency detection**: transparent keyword lexicon (Urgent, Frustrated, Anxious, Confused, Neutral)
- 🔎 **RAG retrieval**: `all-MiniLM-L6-v2` embeddings with FAISS over policy chunks and past tickets
- ♻️ **Ticket de-duplication**: repeated ticket templates are collapsed so retrieval shows varied cases
- 🤖 **LLM reply generation**: Gemini with automatic model fallback, plus an **offline fallback** so the app never breaks
- ⏱️ **Circuit breaker**: if Gemini is slow or blocked, the app pauses it for 5 minutes and stays fast
- 🚨 **Hybrid risk classifier**: text model + fraud keywords + fraud-model probability + transaction rules
- 💳 **Optional transaction details**: enables the fraud model for a specific transaction
- 🧾 **Evidence panel**: shows the exact policies and tickets behind every reply
- 🖥️ **Chat-style UI**: scrollable conversation on the left, agent-assist panel on the right

---

## 🏗️ System Architecture

```
                       ┌───────────────────────────────┐
  Customer message ──▶ │  NLP layer                    │
                       │  • Intent (TF-IDF + LogReg)   │
                       │  • Sentiment / urgency        │
                       └──────────────┬────────────────┘
                                      │
              ┌───────────────────────┼────────────────────────┐
              ▼                       ▼                        ▼
   ┌────────────────────┐  ┌────────────────────┐   ┌─────────────────────┐
   │ Policy retrieval   │  │ Similar tickets    │   │ Risk classifier     │
   │ FAISS (17 chunks)  │  │ FAISS (200 cases)  │   │ text + keywords +   │
   └─────────┬──────────┘  └─────────┬──────────┘   │ fraud model + rules │
             └──────────┬────────────┘              └──────────┬──────────┘
                        ▼                                      │
             ┌────────────────────────┐                        │
             │ Reply generation       │                        │
             │ Gemini  ➜  offline     │                        │
             └──────────┬─────────────┘                        │
                        └───────────────┬──────────────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Action layer + Streamlit UI  │
                         │ risk card • editable reply   │
                         └──────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Classical ML | scikit-learn (TF-IDF, Logistic Regression, Random Forest) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector search | FAISS (`IndexFlatIP`, cosine similarity) |
| LLM | Google Gemini (`google-genai`) with offline fallback |
| UI | Streamlit |
| Training environment | Google Colab + Google Drive |
| Local environment | pipenv / venv |

---

## 📊 Dataset

The data provided with the capstone is small and **synthetic**:

| File | Content | Used for |
|---|---|---|
| `01_support_tickets.csv` | Customer queries, category, resolution | Intent model, risk model, ticket index |
| `02_transactions.csv` | Transaction records with fraud labels | Fraud model |
| `04_qa_pairs.json` | Independent question/answer pairs | Hold-out evaluation |
| Policy `.txt` files (4) | Fraud, KYC, Loan, Refund & Dispute policies | Policy index (120-word chunks, 30-word overlap, 17 chunks) |

The raw dataset is not committed. The trained models and indexes are produced by the notebook.

---

## 📁 Project Structure

```
AI_Powered_Banking_Project/
│
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── README.md
├── .gitignore
│
├── notebook/
│   └── banking_rag_colab.ipynb     # Colab notebook (Blocks 1-13)
│
├── models/
│   ├── intent_model.pkl            # Intent classifier
│   ├── risk_model.pkl              # Text risk classifier
│   ├── fraud_model.pkl             # Transaction fraud model
│   └── pattern_summary.txt         # Fraud pattern summary for prompts
│
├── embeddings/
│   ├── policy_index.faiss          # Policy chunk vectors
│   ├── ticket_index.faiss          # Past-ticket vectors
│   ├── policy_chunks.pkl
│   └── ticket_cases.pkl
│
└── .streamlit/
    └── secrets.toml.example        # Template for the Gemini key
```

### 📓 Notebook Blocks

| Block | Purpose |
|---|---|
| 1-3 | Install libraries, mount Drive, load data |
| 4 | Intent classifier + 3-way evaluation + data audit |
| 5 | Rule-based sentiment detection |
| 6-7 | FAISS indexes, retrieval and pattern summary |
| 8 | Gemini generation with fallback and offline mode |
| 9 | Fraud model + leakage audit |
| 10 | Risk classification and action layer |
| 11 | End-to-end `process_query` pipeline |
| 12 | Evaluation (accuracy, retrieval relevance) |
| 13 | Package models and embeddings into a zip |

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/GeekyVN/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create an environment and install dependencies
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
> The first install is large because of PyTorch. `requirements.txt` points to the **CPU-only** build to keep it smaller. The embedding model (~90 MB) downloads automatically on the first run.

### 3. Add the trained artifacts
Run the Colab notebook (Block 13 creates `banking_rag_artifacts.zip`), unzip it, and make sure the `models/` and `embeddings/` folders sit **next to `app.py`**.

---

## 🔑 Gemini API Key (Optional)

Without a key the app runs in **offline mode** (replies built from the closest resolved ticket). To enable Gemini:

**Option A: secrets file (recommended)**
```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit secrets.toml and paste your key
```

**Option B: environment variable**
```bash
read -s GEMINI_API_KEY && export GEMINI_API_KEY
```

`.streamlit/secrets.toml` is in `.gitignore`, so the key never reaches GitHub.

---

## ▶️ Running the App

```bash
streamlit run app.py
```
Open **http://localhost:8501**. The sidebar shows whether replies come from Gemini or offline mode.

---

## 🎬 Demo Walkthrough

1. **Start a conversation:** click **🚨 Unknown transaction** in the sidebar. The message appears in the chat.
2. **Read the risk card (right panel):** it turns 🔴 **High**, shows intent *Fraud/Unauthorized*, mood *Urgent* and the suggested action (block card, raise dispute, escalate).
3. **Add transaction details:** open **💳 Transaction details**, tick *Attach*, set City = Dubai and International = Yes, then send *"My card was used abroad"*. The fraud-probability bar appears.
4. **Edit and send the reply:** change the suggested reply and press **📤 Send to customer**. It joins the chat.
5. **Review earlier messages:** click **🔍 View analysis** on any customer message to switch the panel.
6. **Check the evidence:** open the **Policies**, **Similar tickets** and **Mood signals** tabs to see what the reply was built from.
7. **Try other cases:** *KYC rejected*, *Loan status*, *Account locked* and *Scam call* examples show Medium and Low risk paths.

---

## 🚦 How the Risk Score Works

The final risk is the **highest** level produced by four independent signals:

| Signal | Rule |
|---|---|
| Text risk model | TF-IDF + Logistic Regression on the message |
| Fraud keywords | "didn't make", "unauthorized", "stolen", "hacked"... only when intent is Fraud/Unauthorized |
| Fraud model | probability ≥ 0.7 → High, ≥ 0.3 → Medium |
| Transaction rules | international / geo-anomaly / velocity flag → High; high-amount flag or ≥ ₹20,000 → Medium |

| Risk | Suggested action |
|---|---|
| 🔴 High | Block card immediately, raise a dispute and escalate to the fraud team |
| 🟡 Medium | Escalate to a human agent, or request pending KYC documents / flag the transaction |
| 🟢 Low | Auto-respond; no escalation needed |

---

## 📈 Model Evaluation

| Metric | Result | Note |
|---|---|---|
| Intent accuracy (shuffled CV) | 1.00 | **Inflated**: tickets repeat ~43 templates |
| Intent accuracy (template-grouped CV) | ~0.65 | Realistic estimate |
| Intent accuracy (20 independent hold-out questions) | 100% | Small sample |
| Risk accuracy (hold-out) | 85% | Small sample |
| Retrieval hit@3 (hold-out) | 100% | Lenient: only 4 policy documents |
| Reply similarity (offline mode, 5 samples) | 0.59 | Offline replies are extractive |

**Evaluation metrics requested by the project:** response accuracy (intent/risk accuracy and reply similarity) and retrieval relevance (hit@k).

---

## ☁️ Deployment on Streamlit Cloud

1. Push the repository to GitHub (the `.gitignore` keeps `secrets.toml` out).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → choose the repo, branch `main`, file `app.py`.
3. Open **Settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
4. Deploy. The first start downloads the embedding model, so it can take a couple of minutes.

---

## ⚠️ Limitations & Honest Notes

- **Synthetic, small data.** Results show the pipeline works, not real-world accuracy.
- **Duplicated templates.** Only 66 unique texts out of 200 tickets, so shuffled scores are inflated; grouped CV is the honest figure.
- **Fraud model leakage.** Features such as city, merchant category, international and geo-anomaly flags separate the classes almost perfectly in this synthetic data (AUC ≈ 1.0). The fraud model is a demo, and the rule-based signals back it up.
- **Rule-based sentiment.** A trained sentiment model was unreliable on this data (~21% accuracy), so a transparent lexicon is used.
- **Offline replies are extractive** and can occasionally be off-topic. A working Gemini key gives noticeably better replies.
- **Latency.** Gemini calls have a 15 s timeout and a 5 minute pause after failures.

---

## 🔮 Future Improvements

- Train on real, de-identified support data with a proper train/test split by customer
- Add a trained sentiment model (e.g. DistilBERT) once labelled data is available
- Re-rank retrieved chunks with a cross-encoder
- Add multilingual support (Hindi and regional languages)
- Log agent edits to improve future drafts
- Add authentication and an audit trail for sent replies

---

## 📸 Screenshots

> *(Add screenshots here: chat view with the risk card, transaction-details form, evidence tabs)*


---

## 👨‍💻 Author

**Vishwesh Neelesh**
GUVI × HCL Capstone Project, AI/ML
- GitHub: [@GeekyVN](https://github.com/GeekyVN)

---

## 📄 License

This project is for educational purposes as part of the GUVI × HCL capstone program.

---

<div align="center">

### ⭐ If you found this project useful, please consider giving it a star! ⭐

*Built with Streamlit 🎈 | Powered by FAISS 🔎 and Gemini ✨*

</div>
