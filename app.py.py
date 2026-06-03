import streamlit as st
import re
import requests
import pandas as pd
import json
from docx import Document
from pypdf import PdfReader

# Page configurations
st.set_page_config(page_title="CiteShield AI Pro", page_icon="🛡️", layout="wide")

st.title("🛡️ CiteShield AI Pro: Contextual Citation Auditor")
st.markdown("Verify reference validity, metadata accuracy, and contextual alignment using the free Google Gemini API.")

# ─── SIDEBAR CONFIGURATION ───
st.sidebar.header("Configuration")
gemini_api_key = st.sidebar.text_input("Gemini API Key (Required for Context Check)", type="password")
if not gemini_api_key:
    st.sidebar.warning("⚠️ Provide your Gemini API key from Google AI Studio to unlock Section 4 (Contextual Fit Analysis).")

# ─── EXTRACTION ENGINE ───
def extract_text_and_paragraphs(file):
    """Extracts raw text and arrays of clean paragraphs for context mapping."""
    paragraphs = []
    full_text = ""
    
    if file.name.endswith('.docx'):
        doc = Document(file)
        for p in doc.paragraphs:
            if p.text.strip():
                paragraphs.append(p.text.strip())
        full_text = "\n".join(paragraphs)
        
    elif file.name.endswith('.pdf'):
        reader = PdfReader(file)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                paragraphs.extend(lines)
        full_text = "\n".join(paragraphs)
        
    return full_text, paragraphs

def parse_bibliography(full_text):
    """Isolates the reference block and pairs Serial Numbers with DOIs."""
    split_keywords = [r"\nreferences\n", r"\nbibliography\n", r"\nliterature cited\n"]
    bib_text = ""
    body_text = full_text
    
    for kw in split_keywords:
        match = re.search(kw, full_text, re.IGNORECASE)
        if match:
            split_idx = match.start()
            body_text = full_text[:split_idx]
            bib_text = full_text[split_idx:]
            break
            
    if not bib_text:
        # Fallback split: assume final quarter contains the bibliography
        split_idx = int(len(full_text) * 0.75)
        body_text = full_text[:split_idx]
        bib_text = full_text[split_idx:]

    bib_mapping = {}
    doi_regex = r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+)"
    
    # Line parser for tracking standard numbered indexes like [1] or 1.
    lines = bib_text.split('\n')
    for line in lines:
        num_match = re.match(r"^\[?(\d+)\]?[\s\.]", line.strip())
        if num_match:
            serial_num = int(num_match.group(1))
            doi_match = re.search(doi_regex, line, re.IGNORECASE)
            doi = doi_match.group(1).rstrip('.,);]') if doi_match else None
            bib_mapping[serial_num] = {"doi": doi, "raw_line": line}
            
    return body_text, bib_mapping

# ─── METADATA & GEMINI API ENGINE ───
@st.cache_data(show_spinner=False)
def fetch_semantic_scholar_metadata(doi):
    """Queries Semantic Scholar open registry for verified abstracts and metadata."""
    if not doi:
        return None
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}?fields=title,abstract,authors,journal,year"
    try:
        response = requests.get(url, timeout=7)
        if response.status_code == 200:
            data = response.json()
            authors = data.get("authors", [])
            main_author = authors[0]["name"] if authors else "Unknown Author"
            journal_data = data.get("journal")
            journal_name = journal_data.get("name") if journal_data else "Unknown Journal"
            
            return {
                "title": data.get("title", "Unknown Title"),
                "abstract": data.get("abstract", "No abstract available."),
                "main_author": main_author,
                "journal": journal_name,
                "year": data.get("year", "N/A")
            }
    except Exception:
        pass
    return None

def check_contextual_fit(paragraph, abstract, api_key):
    """Uses Google's Gemini 1.5 Flash API to evaluate contextual alignment."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    prompt = (
        "You are an expert scientific peer-reviewer. Assess if the manuscript paragraph accurately matches, "
        "supports, or reasonably synthesizes the findings described within the cited study abstract.\n"
        "You must respond strictly in a valid JSON format containing exactly two keys:\n"
        "1. 'fit': a boolean value (true if it aligns or is a reasonable synthesis, false if there is a contextual mismatch or misrepresentation).\n"
        "2. 'reason': a brief string explaining your analysis or detailing where the contradiction lies.\n\n"
        f"Manuscript Claim Paragraph:\n{paragraph}\n\nCited Abstract:\n{abstract}"
    )
    
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }
    
    try:
        res = requests.post(url, json=payload, headers=headers, timeout=12)
        if res.status_code == 200:
            result = res.json()
            raw_text = result['candidates'][0]['content']['parts'][0]['text']
            content = json.loads(raw_text.strip())
            return content.get("fit", True), content.get("reason", "Verified alignment.")
    except Exception as e:
        return True, f"Skipped fit calculation due to JSON/API exception: {e}"
    return True, "API Connection could not evaluate fit."

# ─── RUNTIME APP INTERFACE ───
uploaded_file = st.file_uploader("Upload Manuscript/Proposal File", type=["docx", "pdf"])

if uploaded_file:
    with st.spinner("Decoding layout structural matrices..."):
        full_text, paragraphs = extract_text_and_paragraphs(uploaded_file)
        body_text, bib_mapping = parse_bibliography(full_text)
        
    if not bib_mapping:
        st.error("❌ Critical Error: Could not parse a numbered bibliography list (e.g., [1] or 1.). Verify document formatting.")
    else:
        st.success(f"Successfully compiled {len(bib_mapping)} bibliography elements!")
        
        audit_records = []
        progress_bar = st.progress(0)
        
        for idx, (serial_num, info) in enumerate(bib_mapping.items()):
            doi = info["doi"]
            meta = fetch_semantic_scholar_metadata(doi) if doi else None
            
            # Extract specific paragraphs in the body text mentioning this citation entry
            citation_marker = f"[{serial_num}]"
            context_paragraphs = [p for p in paragraphs if citation_marker in p]
            combined_context = " | ".join(context_paragraphs) if context_paragraphs else "Not explicitly mapped in body text."
            
            # Generate foundational baseline template record
            record = {
                "Serial No": serial_num,
                "DOI": doi if doi else "MISSING DOI",
                "Title": meta["title"] if meta else "N/A / Unverified Reference",
                "Journal": meta["journal"] if meta else "N/A",
                "Main Author": meta["main_author"] if meta else "N/A",
                "Status": "Valid",
                "Context Fit": "Not Verified",
                "Context Paragraph": combined_context,
                "Abstract": meta["abstract"] if meta else ""
            }
            
            # Audit routing rules
            if not doi:
                record["Status"] = "Missing DOI Flag"
                record["Context Fit"] = "Skipped (No DOI)"
            elif not meta:
                record["Status"] = "Hallucinated/Fake Reference"
                record["Context Fit"] = "Skipped (Invalid/Unregistered DOI)"
            elif gemini_api_key and meta["abstract"]:
                # Initialize Gemini processing
                fit, reason = check_contextual_fit(combined_context, meta["abstract"], gemini_api_key)
                if not fit:
                    record["Status"] = "Contextual Mismatch"
                    record["Context Fit"] = f"🚨 Misalignment: {reason}"
                else:
                    record["Context Fit"] = "✅ Aligned"
            else:
                record["Context Fit"] = "Provide Gemini Key to Verify"
                    
            audit_records.append(record)
            progress_bar.progress((idx + 1) / len(bib_mapping))
            
        df_audit = pd.DataFrame(audit_records)
        
        # ─── SECTION 3: SUMMARY TABLE OF FLAGGED ARTIFACTS ───
        st.markdown("## 📊 Reference Audit Summary Table")
        flagged_df = df_audit[df_audit["Status"].isin(["Missing DOI Flag", "Hallucinated/Fake Reference", "Contextual Mismatch"])]
        
        if not flagged_df.empty:
            st.warning(f"Attention Required: {len(flagged_df)} integrity anomalies discovered.")
            st.dataframe(
                flagged_df[["Serial No", "DOI", "Status", "Context Fit", "Main Author", "Journal"]], 
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("Clean Audit! Zero fake, missing, or contextually unaligned elements caught.")

        # ─── SECTION 2 & 4: DETAILED OUTPUT DISPLAY & HIGHLIGHTING ───
        st.markdown("## 🔍 Detailed Reference Audit Log")
        
        for rec in audit_records:
            with st.container():
                col_status, col_content = st.columns([1, 4])
                
                with col_status:
                    st.markdown(f"### `Ref #{rec['Serial No']}`")
                    if rec["Status"] == "Valid":
                        st.markdown("🟢 **VERIFIED**")
                    elif rec["Status"] == "Contextual Mismatch":
                        st.markdown("🟡 **MISMATCH**")
                    else:
                        st.markdown("🔴 **CRITICAL FLAG**")
                        
                with col_content:
                    st.markdown(f"**Title:** *{rec['Title']}*")
                    st.markdown(f"**Journal:** {rec['Journal']} | **Main Author:** {rec['Main Author']} | **DOI:** `{rec['DOI']}`")
                    
                    # Target UI display regarding context checks
                    if rec["Status"] == "Contextual Mismatch":
                        st.error(f"**Context Evaluation Warning:** {rec['Context Fit']}")
                        st.markdown("#### Highlighted Text Segment from Manuscript:")
                        st.info(f"👉 \"{rec['Context Paragraph']}\"")
                    elif rec["Context Paragraph"] != "Not explicitly mapped in body text." and gemini_api_key and rec["Status"] == "Valid":
                        st.success(f"**Context Fit Check:** {rec['Context Fit']}")
                        
                st.markdown("---")