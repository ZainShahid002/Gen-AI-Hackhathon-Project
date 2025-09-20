# app.py (final robust, CPU-safe, polished UI)
import os
import re
import streamlit as st
import pandas as pd
import pdfplumber
from docx import Document
import openpyxl
from faker import Faker
from groq import Groq
from transformers import pipeline
import plotly.express as px
from typing import List, Dict

# ------------------ Config ------------------
st.set_page_config(page_title="GenAI Cyber Shield Firewall", layout="wide", page_icon="🛡️")
fake = Faker()

# ------------------ Header ------------------
HEADER_HTML = """
<div style="background:linear-gradient(90deg,#0f172a,#1e3a8a);padding:18px;border-radius:10px;">
  <h1 style='color:white;margin:0;'>🛡️ GenAI Cyber Shield Firewall</h1>
  <p style='color:#ffd666;margin:0;font-size:16px;'>Detect, redact, and protect before it leaks.</p>
</div>
"""
st.markdown(HEADER_HTML, unsafe_allow_html=True)
st.write("")

# ------------------ Load Secrets ------------------
GROQ_KEY = st.secrets.get("GROQ_API_KEY", "")
if GROQ_KEY:
    try:
        groq_client = Groq(api_key=GROQ_KEY)
    except Exception:
        groq_client = None
else:
    groq_client = None

def groq_summary(text: str) -> str:
    if not groq_client:
        return "Groq API key not set or client failed to initialize."
    try:
        completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": f"Explain the risk of sharing this data and suggest mitigation:\n\n{text}"}],
            model="llama-3.3-70b-versatile",
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Groq error: {e}"

# ------------------ Load breach CSV (free) ------------------
BREACH_CSV_PATH = "./breach_emails.csv"
if os.path.exists(BREACH_CSV_PATH):
    try:
        breach_df = pd.read_csv(BREACH_CSV_PATH)
        breach_emails_set = set(breach_df['email'].str.lower().astype(str).values)
    except Exception:
        breach_emails_set = set()
else:
    breach_emails_set = set()

def check_email_free(email: str) -> bool:
    return email.lower() in breach_emails_set

# ------------------ NER pipeline (CPU-safe) ------------------
@st.cache_resource(show_spinner=False)
def load_ner_pipeline():
    # Choose a lightweight CPU-safe model and create pipeline with device=-1
    model_name = "elastic/distilbert-base-cased-finetuned-conll03-english"
    try:
        ner = pipeline("ner", model=model_name, aggregation_strategy="simple", device=-1)
        return ner
    except Exception as e:
        # final fallback: try default pipeline (some Spaces environments handle this)
        try:
            ner = pipeline("ner", aggregation_strategy="simple", device=-1)
            return ner
        except Exception:
            return None

ner_pipeline = load_ner_pipeline()

# ------------------ Regex detectors to augment NER ------------------
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{3,4}")  # broad phone
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
SALARY_RE = re.compile(r"\b(?:Rs\.?|USD|US\$|\$)?\s?\d{2,3}(?:[,.\d]{0,})\s?(?:k|K|L|l|crore)?\b")
ID_RE = re.compile(r"\bID[:\s]?\d{4,}\b", re.IGNORECASE)

def regex_detect(text: str) -> List[Dict]:
    results = []
    for m in EMAIL_RE.finditer(text):
        results.append({"word": m.group(), "entity_group": "EMAIL"})
    for m in SSN_RE.finditer(text):
        results.append({"word": m.group(), "entity_group": "SSN"})
    for m in PHONE_RE.finditer(text):
        # filter out years and short numbers: phone-like with 7-15 chars
        if len(re.sub(r"\D", "", m.group())) >= 7:
            results.append({"word": m.group(), "entity_group": "PHONE"})
    for m in SALARY_RE.finditer(text):
        results.append({"word": m.group(), "entity_group": "SALARY"})
    for m in ID_RE.finditer(text):
        results.append({"word": m.group(), "entity_group": "ID"})
    return results

# ------------------ File extraction ------------------
def extract_text(file) -> str:
    name = getattr(file, "name", "")
    try:
        if name.lower().endswith(".txt"):
            return file.read().decode(errors="ignore")
        if name.lower().endswith(".pdf"):
            text = ""
            with pdfplumber.open(file) as pdf:
                for p in pdf.pages:
                    page_text = p.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        if name.lower().endswith(".docx"):
            doc = Document(file)
            return "\n".join([p.text for p in doc.paragraphs])
        if name.lower().endswith(".xlsx") or name.lower().endswith(".xls"):
            df = pd.read_excel(file, dtype=str)
            return df.fillna("").to_string(index=False)
    except Exception as e:
        return ""
    return ""

# ------------------ Analyze combined detection ------------------
def analyze_text(text: str):
    # combined approach: run NER (if available), then merge regex hits
    entities = []
    try:
        if ner_pipeline is not None:
            ner_out = ner_pipeline(text)
            # ner_out is list of dicts with keys 'word', 'entity_group'
            for ent in ner_out:
                # normalise
                entities.append({"word": str(ent.get("word")).strip(), "entity_group": ent.get("entity_group")})
    except Exception:
        # on any failure, fall back to empty NER list (we will use regex)
        entities = []

    # Add regex findings (avoid duplicates)
    regex_found = regex_detect(text)
    # deduplicate by (word, entity_group)
    seen = set((e["word"], e["entity_group"]) for e in entities)
    for r in regex_found:
        key = (r["word"], r["entity_group"])
        if key not in seen:
            entities.append(r)
            seen.add(key)

    # Build type counts and percent sensitive
    total_words = max(len(text.split()), 1)
    sensitive_count = len(entities)
    percent_sensitive = (sensitive_count / total_words) * 100
    type_counts = {}
    for e in entities:
        t = e.get("entity_group", "MISC")
        type_counts[t] = type_counts.get(t, 0) + 1

    # traffic light logic
    if percent_sensitive == 0:
        status = ("Safe", "🟢")
    elif percent_sensitive < 20:
        status = ("Warning", "🟡")
    else:
        status = ("Block", "🔴")

    return entities, type_counts, percent_sensitive, status

# ------------------ Redaction ------------------
def redact_text_full(text: str, entities: List[Dict]) -> str:
    # Replace longer matches first to avoid partial replacements
    sorted_ents = sorted(entities, key=lambda e: -len(e["word"]))
    redacted = text
    for ent in sorted_ents:
        # escape regex metacharacters in ent['word']
        w = re.escape(ent["word"])
        # replace all case-insensitive occurrences
        redacted = re.sub(w, "[REDACTED]", redacted, flags=re.IGNORECASE)
    return redacted

# ------------------ UI helpers ------------------
ENTITY_COLORS = {
    "EMAIL": "#FFA15A",
    "PER": "#00CC96",
    "ORG": "#636EFA",
    "LOC": "#EF553B",
    "SSN": "#19D3F3",
    "SALARY": "#FF6692",
    "PHONE": "#F6C85F",
    "ID": "#B6E880",
    "MISC": "#AB63FA",
}

def render_entity_cards(type_counts: Dict):
    if not type_counts:
        st.info("No sensitive entities detected.")
        return
    cols = st.columns(min(len(type_counts), 5))
    for i, (t, cnt) in enumerate(type_counts.items()):
        with cols[i % len(cols)]:
            color = ENTITY_COLORS.get(t, "#E0E0E0")
            st.markdown(f"""
                <div style='background:{color};padding:12px;border-radius:8px;text-align:center;'>
                  <h4 style='margin:4px;color:#fff'>{t}</h4>
                  <div style='font-size:20px;font-weight:700;color:#fff'>{cnt}</div>
                </div>
            """, unsafe_allow_html=True)

# ------------------ Sidebar badges & instructions ------------------
st.sidebar.markdown("### 🔧 Tools")
st.sidebar.info("Upload files (txt, pdf, docx, xlsx). App uses NER + regex for robust detection.")

# ------------------ Page logic (modules) ------------------
module = st.sidebar.radio("Choose module", ["Memory Firewall", "Document Redactor", "Data Breach Checker", "Attack Simulation"])

# MEMORY FIREWALL
if module == "Memory Firewall":
    st.header("Memory Firewall 🔍")
    uploaded = st.file_uploader("Upload file (pdf/docx/txt/xlsx) or paste text below", type=["pdf","docx","txt","xlsx"])
    text_area = st.text_area("Or paste text here (optional)", height=120)
    if uploaded or text_area.strip():
        text = ""
        if uploaded:
            text = extract_text(uploaded)
        if text_area.strip():
            text = (text + "\n" + text_area).strip()
        entities, types, percent, status = analyze_text(text)
        st.subheader(f"Status: {status[1]} {status[0]}")
        st.write(f"Sensitive content: **{percent:.2f}%** of words")
        render_entity_cards(types)
        # show sample list
        if entities:
            st.markdown("**Detected items (sample):**")
            for e in entities[:50]:
                st.write(f"- {e['entity_group']}: `{e['word']}`")
        # suggested redacted version
        redacted = redact_text_full(text, entities)
        st.markdown("**Suggested anonymized version (safe to paste into LLMs):**")
        st.code(redacted, language="text")
        if GROQ_KEY and groq_client:
            with st.expander("AI Risk Summary (Groq)"):
                st.write(groq_summary(text))

# DOCUMENT REDACTOR
elif module == "Document Redactor":
    st.header("Document Redactor ✏️")
    uploaded = st.file_uploader("Upload document to redact", type=["pdf","docx","txt","xlsx"])
    if uploaded:
        text = extract_text(uploaded)
        entities, types, percent, status = analyze_text(text)
        redacted = redact_text_full(text, entities)
        st.write(f"Status: {status[1]} {status[0]}  —  Sensitive {percent:.2f}%")
        render_entity_cards(types)
        st.markdown("**Redacted preview:**")
        st.code(redacted, language="text")
        st.download_button("Download redacted (.txt)", redacted, file_name="redacted.txt")
        # create docx file for download
        fname = "redacted.docx"
        doc = Document()
        for line in redacted.splitlines():
            doc.add_paragraph(line)
        doc.save(fname)
        with open(fname, "rb") as f:
            st.download_button("Download redacted (.docx)", f.read(), file_name=fname)

# DATA BREACH CHECKER
elif module == "Data Breach Checker":
    st.header("Data Breach Checker ⚠️")
    st.info("This uses an offline breach CSV (breach_emails.csv). Upload your own CSV or use sample.")
    email = st.text_input("Enter email to check")
    if st.button("Check"):
        if not email:
            st.warning("Enter an email")
        else:
            found = check_email_free(email)
            if found:
                st.error("⚠️ Found in breach dataset.")
            else:
                st.success("✅ Not found in breach dataset.")
                # show small positive visual
                fig = px.pie(values=[1,0], names=["Safe",""], color_discrete_sequence=["green","lightgrey"])
                st.plotly_chart(fig)

# ATTACK SIMULATION
elif module == "Attack Simulation":
    st.header("Attack Simulation 🎯")
    st.write("Generate fake sensitive documents and test detection/redaction.")
    if st.button("Generate Fake Document"):
        fake_doc = f"Name: {fake.name()}, Email: {fake.email()}, SSN: {fake.ssn()}, Salary: {fake.random_int(30000,120000)}"
        entities, types, percent, status = analyze_text(fake_doc)
        st.markdown("**Fake Document:**")
        st.code(fake_doc)
        st.write(f"Status: {status[1]} {status[0]}  —  Sensitive {percent:.2f}%")
        render_entity_cards(types)
        st.markdown("**Redacted:**")
        st.code(redact_text_full(fake_doc, entities))
        if types:
            labels = list(types.keys())
            values = list(types.values())
            colors = [ENTITY_COLORS.get(k, "#ccc") for k in labels]
            fig = px.pie(values=values, names=labels, color_discrete_sequence=colors)
            st.plotly_chart(fig)
        if GROQ_KEY and groq_client:
            with st.expander("AI Risk Summary (Groq)"):
                st.write(groq_summary(fake_doc))

# ------------------ Footer ------------------
st.write("")
st.markdown("---")
st.caption("GenAI Cyber Shield Firewall — demo. For production, validate models & privacy controls.")
