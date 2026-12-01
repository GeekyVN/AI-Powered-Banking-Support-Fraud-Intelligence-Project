"""AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG) - Streamlit app.

Pipeline: query -> intent + sentiment -> retrieval (policies and similar past tickets)
-> grounded reply (Gemini, or an offline reply if Gemini is unavailable)
-> risk level -> suggested action.
"""
import html
import os
import re
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except Exception as import_error:  # show the real cause instead of a bare traceback
    import sys
    st.error(f"Import failed: {type(import_error).__name__}: {import_error}")
    st.code(f"Python {sys.version}")
    st.stop()

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
EMBED_DIR = BASE_DIR / "embeddings"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
PREFERRED_GEMINI_MODEL = "gemini-2.5-flash"
MAX_MODEL_ATTEMPTS = 2
GEMINI_TIMEOUT_MS = 15000
COOLDOWN_SECONDS = 300
HIGH_AMOUNT_INR = 20000

CATEGORICAL_FEATURES = [
    "merchant_category", "transaction_type", "city", "day_of_week",
    "is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag",
]
NUMERIC_FEATURES = ["amount_inr", "hour_of_day"]
FRAUD_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
FRAUD_KEYWORDS = ["didn't make", "did not make", "unauthorized", "not me", "stolen", "hacked"]

# Strong scam/phishing signals: treated as fraud whatever the intent model says
SCAM_PHRASES = ["otp", "cvv", "pretending", "pretend", "impersonat", "phishing", "scam",
                "fake call", "suspicious call", "suspicious link", "shared my pin",
                "asked for my pin", "asked for my password", "asked for my card"]

POLICY_NAMES = {
    "fraud_handling_policy.txt": "Fraud Handling Policy",
    "kyc_policy.txt": "KYC Policy",
    "loan_processing_policy.txt": "Loan Processing Policy",
    "refund_dispute_policy.txt": "Refund & Dispute Policy",
}

URGENT_PHRASES = [
    "urgent", "immediately", "asap", "right now", "emergency", "help me",
    "please help", "quickly", "at once", "as soon as possible",
]
FRUSTRATED_PHRASES = [
    "frustrated", "fed up", "still not", "again and again", "third time",
    "no response", "nobody", "useless", "worst", "pathetic", "unacceptable",
    "ridiculous", "angry", "waiting for days", "waiting since",
]
ANXIOUS_PHRASES = [
    "worried", "scared", "afraid", "panic", "anxious", "stuck", "didn't make",
    "did not make", "not me", "unauthorized", "stolen", "hacked", "fraud",
    "lost money", "money deducted", "blocked",
]
CONFUSED_PHRASES = [
    "confused", "don't understand", "do not understand", "not sure", "unclear",
    "how do i", "why was", "why is", "doesn't make sense",
]
URGENT_LABELS = {"Urgent", "Frustrated", "Anxious"}


class GeminiUnavailableError(RuntimeError):
    """Gemini cannot be used at all (project blocked, billing needed, bad key)."""


# ----------------------------------------------------------------------------
# Gemini helpers (optional: the app falls back to offline replies without it)
# ----------------------------------------------------------------------------
def get_api_key():
    """Read the Gemini key from Streamlit secrets or an environment variable."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets file configured
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def rank_models(model_names: list) -> list:
    """Order text models: stable Flash, then Flash-Lite, then Pro, then previews."""
    skip = ["image", "tts", "live", "audio", "embed", "imagen", "veo", "robotics",
            "computer-use", "aqa", "learnlm", "gemma", "native", "deep-research",
            "thinking-exp"]

    def sort_key(name: str):
        lowered = name.lower()
        is_preview = any(tag in lowered for tag in ("preview", "exp", "-latest"))
        family = 1 if "flash-lite" in lowered else 0 if "flash" in lowered else 2
        match = re.search(r"gemini-(\d+(?:\.\d+)?)", lowered)
        version = float(match.group(1)) if match else 0.0
        return (is_preview, family, -version, name)

    usable = [n for n in model_names
              if "gemini" in n.lower() and not any(k in n.lower() for k in skip)]
    ranked = sorted(usable, key=sort_key)
    if PREFERRED_GEMINI_MODEL in model_names:
        ranked = [PREFERRED_GEMINI_MODEL] + [n for n in ranked if n != PREFERRED_GEMINI_MODEL]
    return ranked


def init_llm() -> dict:
    """Create the Gemini client state; never raises, so the app always starts."""
    llm = {"client": None, "models": [], "active": None, "blocked": False, "note": ""}
    api_key = get_api_key()
    if not api_key:
        llm.update(blocked=True, note="No GEMINI_API_KEY found, using offline replies.")
        return llm
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
        names = [m.name.replace("models/", "") for m in client.models.list()
                 if "generateContent" in (m.supported_actions or [])]
        llm["client"] = client
        llm["models"] = rank_models(names)
    except Exception as error:  # missing package, bad key, network
        llm.update(blocked=True, note=f"Gemini setup failed ({type(error).__name__}).")
    return llm


def generate_text(llm: dict, prompt: str) -> str:
    """Call Gemini, trying the next model on temporary errors.

    401/403 errors (blocked project, billing, bad key) raise GeminiUnavailableError,
    because another model cannot fix them.
    """
    from google.genai import errors as genai_errors
    from google.genai import types

    ordered = ([llm["active"]] if llm["active"] else []) + [
        m for m in llm["models"] if m != llm["active"]
    ]
    if not ordered:
        raise GeminiUnavailableError("No Gemini models are available for this key.")

    last_error = None
    for model_name in ordered[:MAX_MODEL_ATTEMPTS]:
        try:
            response = llm["client"].models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            if response.text:
                llm["active"] = model_name
                return response.text.strip()
            last_error = f"{model_name} returned an empty response"
        except genai_errors.APIError as error:
            last_error = error
            fatal = error.code in (401, 403) or (error.code == 400 and "API key" in str(error))
            if fatal:
                raise GeminiUnavailableError(f"HTTP {error.code}: {error}") from error
        except Exception as error:  # timeouts and network errors
            last_error = error
    raise RuntimeError(f"No Gemini model worked. Last error: {last_error}")


# ----------------------------------------------------------------------------
# Loading models and indexes (cached across reruns)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models and indexes...")
def load_resources() -> dict:
    """Load every saved model, index and lookup table once per server process."""
    res = {
        "intent_model": joblib.load(MODEL_DIR / "intent_model.pkl"),
        "risk_model": joblib.load(MODEL_DIR / "risk_model.pkl"),
        "fraud_model": joblib.load(MODEL_DIR / "fraud_model.pkl"),
        "pattern_summary": (MODEL_DIR / "pattern_summary.txt").read_text(encoding="utf-8"),
        "policy_index": faiss.read_index(str(EMBED_DIR / "policy_index.faiss")),
        "ticket_index": faiss.read_index(str(EMBED_DIR / "ticket_index.faiss")),
        "policy_chunks": joblib.load(EMBED_DIR / "policy_chunks.pkl"),
        "ticket_cases": joblib.load(EMBED_DIR / "ticket_cases.pkl"),
        "embed_model": SentenceTransformer(EMBED_MODEL_NAME),
    }
    # Dropdown choices come straight from what the fraud model was trained on
    encoder = res["fraud_model"].named_steps["prep"].named_transformers_["cat"]
    res["tx_options"] = {
        name: [str(v) for v in values]
        for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
    res["llm"] = init_llm()
    return res


# ----------------------------------------------------------------------------
# NLP layer
# ----------------------------------------------------------------------------
def classify_intent(res: dict, query: str) -> str:
    """Return the predicted support category for a customer query."""
    text = query.lower()
    if any(re.search(rf"\b{re.escape(p)}", text) for p in SCAM_PHRASES):
        return "Fraud/Unauthorized"
    return res["intent_model"].predict([query])[0]


def detect_sentiment(query: str) -> dict:
    """Detect the customer's emotional state and urgency using a keyword lexicon."""
    text = query.lower()
    signals = []

    def count_hits(phrases: list, tag: str) -> int:
        found = [p for p in phrases if p in text]
        signals.extend(f"{tag}: {p}" for p in found)
        return len(found)

    scores = {
        "Urgent": count_hits(URGENT_PHRASES, "urgent"),
        "Frustrated": count_hits(FRUSTRATED_PHRASES, "frustrated"),
        "Anxious": count_hits(ANXIOUS_PHRASES, "anxious"),
        "Confused": count_hits(CONFUSED_PHRASES, "confused"),
    }
    if query.count("!") >= 2:
        scores["Urgent"] += 1
        signals.append("urgent: multiple exclamation marks")

    letters = [c for c in query if c.isalpha()]
    if len(letters) > 15 and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        scores["Frustrated"] += 1
        signals.append("frustrated: ALL CAPS")

    label = max(scores, key=scores.get) if max(scores.values()) > 0 else "Neutral"
    return {"sentiment": label, "urgent": label in URGENT_LABELS, "signals": signals}


# ----------------------------------------------------------------------------
# Retrieval (RAG)
# ----------------------------------------------------------------------------
def to_template(text: str) -> str:
    """Mask amounts, dates and numbers so repeated ticket wording can be de-duplicated."""
    text = re.sub(r"₹[\d,]+", "₹AMT", text)
    text = re.sub(r"\d{1,2}-[A-Za-z]{3}-\d{4}", "DATE", text)
    return re.sub(r"\d+", "N", text)


def embed_query(res: dict, query: str):
    """Embed one query as a normalized float32 vector."""
    return res["embed_model"].encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")


def retrieve_policies(res: dict, query: str, k: int = 3) -> list:
    """Return the top-k most relevant policy chunks."""
    scores, ids = res["policy_index"].search(embed_query(res, query), k)
    return [
        {**res["policy_chunks"][i], "score": round(float(s), 3)}
        for s, i in zip(scores[0], ids[0]) if i != -1
    ]


def retrieve_similar_tickets(res: dict, query: str, k: int = 2) -> list:
    """Return the top-k similar past tickets, skipping near-duplicate templates."""
    index = res["ticket_index"]
    scores, ids = index.search(embed_query(res, query), min(k * 10, index.ntotal))
    results, seen = [], set()
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        case = res["ticket_cases"][idx]
        template = to_template(case["query_text"])
        if template in seen:
            continue
        seen.add(template)
        results.append({**case, "score": round(float(score), 3)})
        if len(results) == k:
            break
    return results


# ----------------------------------------------------------------------------
# Risk classification and action layer
# ----------------------------------------------------------------------------
def fraud_probability(res: dict, tx: dict) -> float:
    """Return the fraud model's probability for one transaction."""
    row = pd.DataFrame([tx])[FRAUD_FEATURES]
    return float(res["fraud_model"].predict_proba(row)[0][1])


def transaction_rule_risk(tx: dict) -> str:
    """Rule-based risk from transaction details, independent of the fraud model."""
    if any(tx.get(flag) == "Yes" for flag in ("is_international", "geo_anomaly_flag", "velocity_flag")):
        return "High"
    if tx.get("high_amount_flag") == "Yes" or tx.get("amount_inr", 0) >= HIGH_AMOUNT_INR:
        return "Medium"
    return "Low"


def classify_risk(res: dict, query: str, intent: str, fraud_prob=None, tx=None) -> str:
    """Take the highest risk from the text model, fraud keywords, fraud model and rules."""
    levels = [res["risk_model"].predict([query])[0]]
    if intent == "Fraud/Unauthorized" and any(
            k in query.lower() for k in FRAUD_KEYWORDS + SCAM_PHRASES):
        levels.append("High")
    if fraud_prob is not None:
        levels.append("High" if fraud_prob >= 0.7 else "Medium" if fraud_prob >= 0.3 else "Low")
    if tx:
        levels.append(transaction_rule_risk(tx))
    return max(levels, key=lambda level: RISK_ORDER[level])


def suggest_action(risk: str, intent: str) -> str:
    """Map risk level and intent to a suggested next action for the agent."""
    if risk == "High":
        return "Block card immediately, raise a dispute and escalate to the fraud team"
    if risk == "Medium":
        if intent == "KYC":
            return "Request the pending KYC documents and flag for verification review"
        if intent == "Fraud/Unauthorized":
            return "Flag the transaction for review, request details and consider a temporary card block"
        return "Escalate to a human agent for review"
    return "Auto-respond; no escalation needed"


# ----------------------------------------------------------------------------
# Response generation
# ----------------------------------------------------------------------------
def clean_resolution(text: str) -> str:
    """Remove reference numbers, ticket ids and scores that belong to other customers."""
    text = re.sub(r"\s*\(Ref #\w+\)", "", text)
    text = re.sub(r"\s*#TKT\d+", "", text)
    text = re.sub(r"\s*\(\d+\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def offline_response(res: dict, query: str, intent: str, policies: list) -> str:
    """Build a reply from the closest resolved case of the same category (no LLM)."""
    same_category = [
        t for t in retrieve_similar_tickets(res, query, k=5) if t["category"] == intent
    ]
    if not same_category:
        return ("Thank you for contacting us. A human agent will review your request "
                "and follow up shortly.")
    resolution = clean_resolution(same_category[0]["resolution_text"])
    policy_note = ""
    if intent != "Account Access":  # no policy document covers account access
        names = list(dict.fromkeys(POLICY_NAMES.get(p["source"], p["source"]) for p in policies))
        if names:
            policy_note = f" Relevant policy: {', '.join(names[:2])}."
    return (f"In a similar case the outcome was: {resolution}{policy_note} "
            "A human agent will confirm the details for your account.")


def build_prompt(query: str, intent: str, policies: list, tickets: list, patterns) -> str:
    """Assemble the grounded prompt from the retrieved context."""
    policy_text = "\n\n".join(f"[{p['source']}] {p['text']}" for p in policies)
    case_text = "\n\n".join(
        f"Past query: {t['query_text']}\nPast resolution: {clean_resolution(t['resolution_text'])}"
        for t in tickets
    )
    pattern_text = f"\nTransaction patterns: {patterns}\n" if patterns else ""
    return f"""You are a banking customer support assistant.

Customer query: "{query}"
Detected category: {intent}

POLICY CONTEXT:
{policy_text}

SIMILAR PAST CASES:
{case_text}
{pattern_text}
Rules:
- Answer ONLY using the context above. Do not invent timelines, fees, limits or reference numbers.
- If the context does not cover the question, say so and tell the customer a human agent will follow up.
- Be concise (under 120 words), polite and clear about the next steps the customer should take."""


def generate_response(res: dict, query: str, intent: str, policies: list,
                      tickets: list, patterns) -> tuple:
    """Return (reply, source label); falls back to an offline reply if Gemini fails."""
    llm = res["llm"]
    cooling = time.time() < llm.get("cooldown_until", 0)
    if cooling:
        return offline_response(res, query, intent, policies), "Offline (Gemini slow, paused 5 min)"
    if not llm["blocked"] and llm["client"] is not None:
        try:
            reply = generate_text(llm, build_prompt(query, intent, policies, tickets, patterns))
            return reply, f"Gemini ({llm['active']})"
        except GeminiUnavailableError as error:
            llm["blocked"] = True
            llm["note"] = f"Gemini is blocked for this project: {str(error)[:160]}"
        except Exception:  # timeouts etc.: pause Gemini so later queries stay fast
            llm["cooldown_until"] = time.time() + COOLDOWN_SECONDS
            return offline_response(res, query, intent, policies), "Offline (Gemini failed, paused 5 min)"
    return offline_response(res, query, intent, policies), "Offline (no LLM)"


def process_query(res: dict, query: str, tx=None) -> dict:
    """Run the full pipeline for one customer query."""
    intent = classify_intent(res, query)
    policies = retrieve_policies(res, query)
    tickets = retrieve_similar_tickets(res, query)
    fraud_prob = fraud_probability(res, tx) if tx else None
    risk = classify_risk(res, query, intent, fraud_prob, tx)
    patterns = res["pattern_summary"] if intent == "Fraud/Unauthorized" else None
    reply, reply_source = generate_response(res, query, intent, policies, tickets, patterns)
    return {
        "intent": intent,
        "sentiment": detect_sentiment(query),
        "risk": risk,
        "fraud_probability": fraud_prob,
        "action": suggest_action(risk, intent),
        "reply": reply,
        "reply_source": reply_source,
        "policies": policies,
        "tickets": tickets,
    }


# ----------------------------------------------------------------------------
# User interface: chat on the left, agent-assist panel on the right
# ----------------------------------------------------------------------------
EXAMPLE_QUERIES = {
    "🚨 Unknown transaction": "I see a transaction of ₹10,000 I didn't make. Please help me urgently!",
    "🪪 KYC rejected": "My KYC verification keeps getting rejected and I am frustrated.",
    "🏠 Loan status": "What is the status of my home loan application?",
    "🔒 Account locked": "I cannot log in to my account, it says my account is locked.",
    "📩 Scam call": "Someone called pretending to be from the bank and asked for my OTP.",
}
RISK_STYLE = {
    "High": {"icon": "🔴", "color": "220, 53, 69"},
    "Medium": {"icon": "🟡", "color": "255, 193, 7"},
    "Low": {"icon": "🟢", "color": "40, 167, 69"},
}
WELCOME = ("Hello! I am the support copilot. Type a customer message below, or pick an "
           "example from the sidebar, and I will classify it, check the risk and "
           "draft a reply you can edit and send.")


def init_state() -> None:
    """Create the session-state keys the UI relies on."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("analyses", [])
    st.session_state.setdefault("selected", None)
    st.session_state.setdefault("queued", None)
    st.session_state.setdefault("toast", None)


def default_index(options: list, preferred: str) -> int:
    """Index of the preferred option, or 0 if it is not in the list."""
    return options.index(preferred) if preferred in options else 0


def transaction_form(options: dict):
    """Optional transaction details (sidebar); returns a feature dict or None."""
    with st.expander("💳 Transaction details (optional)"):
        if not st.checkbox("Attach to the next message", key="tx_on",
                           help="Enables the fraud model for the next customer message."):
            st.caption("Off: only the message text is analysed.")
            return None
        amount = st.number_input("Amount (INR)", min_value=0.0, value=1000.0, step=500.0)
        hour = st.slider("Hour of day", 0, 23, 12)
        merchant = st.selectbox("Merchant category", options["merchant_category"])
        tx_type = st.selectbox("Transaction type", options["transaction_type"])
        city = st.selectbox("City", options["city"], index=default_index(options["city"], "Mumbai"))
        day = st.selectbox("Day of week", options["day_of_week"])
        international = st.selectbox("International?", options["is_international"],
                                     index=default_index(options["is_international"], "No"))
        velocity = st.selectbox("Unusual frequency?", options["velocity_flag"],
                                index=default_index(options["velocity_flag"], "No"))
        geo = st.selectbox("Geographic anomaly?", options["geo_anomaly_flag"],
                           index=default_index(options["geo_anomaly_flag"], "No"))
        high = st.selectbox("Above normal amount?", options["high_amount_flag"],
                            index=default_index(options["high_amount_flag"], "No"))
        return {
            "amount_inr": amount, "hour_of_day": hour, "merchant_category": merchant,
            "transaction_type": tx_type, "city": city, "day_of_week": day,
            "is_international": international, "velocity_flag": velocity,
            "geo_anomaly_flag": geo, "high_amount_flag": high,
        }


def queue_example(text: str) -> None:
    """Button callback: queue an example message for the next run."""
    st.session_state.queued = text


def clear_conversation() -> None:
    """Button callback: reset the chat and the analysis panel."""
    st.session_state.messages = []
    st.session_state.analyses = []
    st.session_state.selected = None


def select_analysis(index: int) -> None:
    """Button callback: show a message's analysis in the side panel."""
    st.session_state.selected = index


def send_reply(index: int) -> None:
    """Button callback: send the (possibly edited) reply to the customer."""
    text = st.session_state.get(f"reply_{index}", "").strip()
    if not text:
        return
    st.session_state.messages.append({"role": "assistant", "content": text, "analysis_idx": None})
    st.session_state.analyses[index]["sent"] = True
    st.session_state.toast = "Reply sent to the customer ✅"


def render_status(res: dict) -> None:
    """Show which reply engine is active and offer a retry."""
    llm = res["llm"]
    if not llm["blocked"] and llm["client"] is not None:
        st.success("Replies: Gemini (offline fallback ready)")
    else:
        st.warning("Replies: offline mode (no LLM)")
        if llm["note"]:
            st.caption(llm["note"])
    if st.button("🔄 Retry Gemini connection"):
        st.cache_resource.clear()
        st.rerun()


def render_sidebar_body(res: dict):
    """Sidebar controls; returns the optional transaction details."""
    st.header("🏦 Support Copilot")
    st.caption("System status")
    status_box = st.container()
    st.divider()
    st.caption("Try an example")
    for label, text in EXAMPLE_QUERIES.items():
        st.button(label, key=f"ex_{label}", on_click=queue_example, args=(text,))
    st.divider()
    tx = transaction_form(res["tx_options"])
    st.divider()
    analyses = st.session_state.analyses
    if analyses:
        counts = {lvl: sum(a["risk"] == lvl for a in analyses) for lvl in RISK_STYLE}
        st.caption("This session")
        st.write(" · ".join(f"{RISK_STYLE[l]['icon']} {counts[l]} {l}" for l in RISK_STYLE))
    st.button("🗑️ Clear conversation", on_click=clear_conversation)
    st.caption("Demo on synthetic data. Suggested actions are for agent review.")
    return tx, status_box


def render_chat(box) -> None:
    """Draw the scrollable conversation inside the given container."""
    with box:
        if not st.session_state.messages:
            with st.chat_message("assistant", avatar="🏦"):
                st.write(WELCOME)
            return
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                with st.chat_message("user", avatar="🧑"):
                    st.write(msg["content"])
                    idx = msg.get("analysis_idx")
                    if idx is not None:
                        info = st.session_state.analyses[idx]
                        badge = RISK_STYLE[info["risk"]]["icon"]
                        tag = f"{badge} {info['risk']} risk · {info['intent']}"
                        if msg.get("has_tx"):
                            tag += " · 💳 transaction attached"
                        st.caption(tag)
                        st.button("🔍 View analysis" if st.session_state.selected != idx
                                  else "👉 Viewing", key=f"view_{i}", on_click=select_analysis,
                                  args=(idx,), disabled=st.session_state.selected == idx)
            else:
                with st.chat_message("assistant", avatar="🏦"):
                    st.write(msg["content"])
                    st.caption("Sent to customer")


def risk_card(result: dict) -> str:
    """HTML card with the risk level and the suggested action."""
    style = RISK_STYLE[result["risk"]]
    return (
        f"<div style='border-left:6px solid rgb({style['color']});"
        f"background:rgba({style['color']},0.14);padding:12px 16px;border-radius:8px;'>"
        f"<div style='font-size:0.8rem;opacity:0.75;'>RISK LEVEL</div>"
        f"<div style='font-size:1.6rem;font-weight:700;'>{style['icon']} {html.escape(result['risk'].upper())}</div>"
        f"<div style='margin-top:6px;'>{html.escape(result['action'])}</div></div>"
    )


def render_panel(box) -> None:
    """Draw the agent-assist panel for the selected analysis."""
    with box:
        idx = st.session_state.selected
        if idx is None or idx >= len(st.session_state.analyses):
            st.subheader("🧠 Agent assist")
            st.info("Send a customer message and the risk level, suggested reply and "
                    "evidence will appear here.")
            return
        result = st.session_state.analyses[idx]
        st.subheader("🧠 Agent assist")
        st.markdown(risk_card(result), unsafe_allow_html=True)

        sentiment = result["sentiment"]
        mood = sentiment["sentiment"] + (" ⚡ urgent" if sentiment["urgent"] else "")
        col_a, col_b = st.columns(2)
        col_a.markdown(f"**Intent**  \n{result['intent']}")
        col_b.markdown(f"**Customer mood**  \n{mood}")

        fraud_prob = result["fraud_probability"]
        if fraud_prob is None:
            st.caption("Fraud model: add transaction details in the sidebar to enable it.")
        else:
            st.caption(f"Fraud model probability: {fraud_prob:.0%}")
            st.progress(min(max(fraud_prob, 0.0), 1.0))

        st.markdown("**✍️ Suggested reply** (edit before sending)")
        st.text_area("Suggested reply", value=result["reply"], height=190,
                     key=f"reply_{idx}", label_visibility="collapsed")
        st.button("📤 Send to customer", type="primary", key=f"send_{idx}",
                  on_click=send_reply, args=(idx,))
        note = f"Source: {result['reply_source']}"
        st.caption(note + (" · already sent" if result.get("sent") else ""))

        tab_policy, tab_cases, tab_mood = st.tabs(["📜 Policies", "🎫 Similar tickets", "💬 Mood signals"])
        with tab_policy:
            for policy in result["policies"]:
                name = POLICY_NAMES.get(policy["source"], policy["source"])
                with st.expander(f"{name} · similarity {policy['score']}"):
                    st.write(policy["text"])
        with tab_cases:
            for ticket in result["tickets"]:
                with st.expander(f"{ticket['ticket_id']} · {ticket['category']}"):
                    st.write(ticket["query_text"])
                    st.caption("Resolution: " + clean_resolution(ticket["resolution_text"]))
        with tab_mood:
            if sentiment["signals"]:
                for signal in sentiment["signals"]:
                    st.write(f"- {signal}")
            else:
                st.caption("No emotional or urgency keywords found.")


def handle_message(res: dict, text: str, tx) -> None:
    """Run the pipeline for one customer message and store the outcome."""
    try:
        with st.spinner("Analyzing..."):
            result = process_query(res, text, tx)
    except Exception as error:  # keep the UI alive on unexpected failures
        st.error(f"Something went wrong while processing the query: "
                 f"{type(error).__name__}: {error}")
        return
    st.session_state.analyses.append(result)
    index = len(st.session_state.analyses) - 1
    st.session_state.messages.append(
        {"role": "user", "content": text, "analysis_idx": index, "has_tx": bool(tx)})
    st.session_state.selected = index


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="Banking Support Copilot", page_icon="🏦", layout="wide")
    init_state()

    try:
        res = load_resources()
    except FileNotFoundError as error:
        st.error(f"A required model or index file is missing: {error}. "
                 "Keep the 'models' and 'embeddings' folders next to app.py.")
        st.stop()
    except Exception as error:  # corrupted file, version mismatch, etc.
        st.error(f"Could not load the models: {type(error).__name__}: {error}")
        st.stop()

    with st.sidebar:
        tx, status_box = render_sidebar_body(res)

    st.title("Banking Support & Fraud Intelligence")
    st.caption("Customer conversation on the left, AI assistance on the right.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        chat_box = st.container(height=520, border=True)
        prompt = st.chat_input("Type the customer's message...")
    panel_box = right.container()

    incoming = st.session_state.queued or prompt
    st.session_state.queued = None
    if incoming and incoming.strip():
        handle_message(res, incoming.strip(), tx)

    render_chat(chat_box)
    render_panel(panel_box)

    # Drawn last so the status reflects a Gemini failure from this same run
    with status_box:
        render_status(res)
    toast = st.session_state.toast
    if toast:
        st.session_state.toast = None
        st.toast(toast)


main()
