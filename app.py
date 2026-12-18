"""
CO-PO Attainment Agent (Streamlit + pandas + Gemini)

Run:
    pip install streamlit pandas openpyxl google-genai
    streamlit run co_po_agent.py

Design notes
------------
* Attainment numbers are computed deterministically with pandas (auditable).
* Gemini is used only for the friendly conversational layer: explaining
  results, suggesting improvement actions, answering follow-up questions.
* Only aggregated results (never student-level rows) are sent to the model.
"""

import io
import re

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

N_CO, N_PO = 6, 11
CO_LABELS = [f"CO{i}" for i in range(1, N_CO + 1)]
PO_LABELS = [f"PO{i}" for i in range(1, N_PO + 1)]
DEFAULT_MODEL = "gemini-3.8-flash"  # editable in the sidebar; verify the exact ID in Google AI Studio

SYSTEM_PROMPT = """You are 'Attain', a warm, encouraging assistant for faculty members
doing Outcome-Based Education (OBE) analysis. You help interpret CO (Course Outcome)
and PO (Program Outcome) attainment. Be friendly, concise and academically precise.
Use the supplied computed tables as the single source of truth; never invent numbers.
When attainment is low, suggest constructive, practical remedial actions (e.g., bridge
sessions, additional assignments, rubric revision, CO-assessment alignment).
Greet the user kindly and end with a short offer of further help."""


# ---------------------------------------------------------------- parsing ---
def norm_label(value, prefix):
    m = re.search(rf"{prefix}\s*[-_]?\s*(\d+)", str(value), re.I)
    return f"{prefix}{int(m.group(1))}" if m else None


def load_marks(file) -> pd.DataFrame:
    """Rows = students; columns = optional ID + CO1..CO6 (marks out of 10)."""
    df = pd.read_excel(file)
    rename, id_cols = {}, []
    for c in df.columns:
        lab = norm_label(c, "CO")
        if lab in CO_LABELS:
            rename[c] = lab
        else:
            id_cols.append(c)
    df = df.rename(columns=rename)
    missing = [c for c in CO_LABELS if c not in df.columns]
    if missing:
        raise ValueError(f"Marks file is missing column(s): {', '.join(missing)}")
    marks = df[CO_LABELS].apply(pd.to_numeric, errors="coerce")
    if id_cols:
        marks.insert(0, "Student", df[id_cols[0]].astype(str))
    else:
        marks.insert(0, "Student", [f"S{i + 1}" for i in range(len(marks))])
    return marks.dropna(subset=CO_LABELS, how="all").reset_index(drop=True)


def load_mapping(file) -> pd.DataFrame:
    """Rows = CO1..CO6; columns = PO1..PO11; values 0-3 (blank = 0)."""
    df = pd.read_excel(file)
    df = df.set_index(df.columns[0])
    df.index = [norm_label(i, "CO") for i in df.index]
    df.columns = [norm_label(c, "PO") or c for c in df.columns]
    df = df.loc[[i for i in df.index if i in CO_LABELS],
                [c for c in df.columns if c in PO_LABELS]]
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
    return df.reindex(index=CO_LABELS, columns=PO_LABELS).fillna(0)


# ------------------------------------------------------------ computation ---
def compute_attainment(marks, mapping, max_marks, target_pct, l3, l2, l1):
    threshold = max_marks * target_pct / 100
    rows = []
    for co in CO_LABELS:
        s = marks[co].dropna()
        pct = (s >= threshold).mean() * 100 if len(s) else float("nan")
        level = 3 if pct >= l3 else 2 if pct >= l2 else 1 if pct >= l1 else 0
        rows.append({"CO": co, "Students": len(s), "Mean (/10)": round(s.mean(), 2),
                     f"% students >= {threshold:g}": round(pct, 1), "Attainment level": level})
    co_df = pd.DataFrame(rows).set_index("CO")

    levels = co_df["Attainment level"]
    po_rows = {}
    for po in PO_LABELS:
        w = mapping[po]
        po_rows[po] = (levels * w).sum() / w.sum() if w.sum() > 0 else float("nan")
    po_df = pd.DataFrame({"PO attainment (0-3)": po_rows}).round(2)
    po_df["Mapped COs"] = [", ".join(mapping.index[mapping[p] > 0]) or "-" for p in PO_LABELS]
    return co_df, po_df


def template_bytes():
    marks = pd.DataFrame({"Student": ["Student 1", "Student 2"],
                          **{co: [8, 6] for co in CO_LABELS}})
    mapping = pd.DataFrame(0, index=CO_LABELS, columns=PO_LABELS)
    mapping.index.name = "CO/PO"
    mapping.iloc[0, 0] = 3
    buf1, buf2 = io.BytesIO(), io.BytesIO()
    marks.to_excel(buf1, index=False)
    mapping.reset_index().to_excel(buf2, index=False)
    return buf1.getvalue(), buf2.getvalue()


# ------------------------------------------------------------------ agent ---
def gemini_reply(client, model, history, context):
    contents = [types.Content(role="user", parts=[types.Part(
        text=f"Computed results (source of truth):\n{context}")])]
    contents.append(types.Content(role="model", parts=[types.Part(
        text="Thanks, I have the results and will rely on them.")]))
    for m in history:
        contents.append(types.Content(role="user" if m["role"] == "user" else "model",
                                      parts=[types.Part(text=m["content"])]))
    resp = client.models.generate_content(
        model=model, contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                           temperature=0.4))
    return resp.text


# --------------------------------------------------------------------- UI ---
st.set_page_config(page_title="CO-PO Attainment Agent", page_icon="🎓", layout="wide")
st.title("CO-PO Attainment Agent | Prof. Rahul M. Samant")
st.caption("Upload your assignment marks and CO-PO mapping; I'll compute attainment and walk you through it.")

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Gemini API key", type="password",
                            help="Free key: Google AI Studio. Kept only in this session.")
    model_name = st.text_input("Model", value=DEFAULT_MODEL)
    st.subheader("Attainment rules")
    max_marks = st.number_input("Max marks per assignment", 1.0, 100.0, 10.0)
    target_pct = st.slider("Target score (% of max)", 40, 90, 60)
    l3 = st.slider("Level 3 if % students meeting target ≥", 50, 100, 70)
    l2 = st.slider("Level 2 if ≥", 30, 100, 60)
    l1 = st.slider("Level 1 if ≥", 10, 100, 50)
    t1, t2 = template_bytes()
    st.download_button("⬇️ Marks template", t1, "marks_template.xlsx")
    st.download_button("⬇️ CO-PO  template", t2, "copo_template.xlsx")

c1, c2 = st.columns(2)
marks_file = c1.file_uploader("1️⃣ Assignment marks (.xlsx): Student, CO1…CO6 (out of 10)", type=["xlsx"])
map_file = c2.file_uploader("2️⃣ CO-PO mapping table (.xlsx): rows CO1…CO6, columns PO1…PO11", type=["xlsx"])

if "history" not in st.session_state:
    st.session_state.history, st.session_state.context = [], None

if st.button("Compute attainment ✨", type="primary", disabled=not (marks_file and map_file)):
    try:
        marks, mapping = load_marks(marks_file), load_mapping(map_file)
        co_df, po_df = compute_attainment(marks, mapping, max_marks, target_pct, l3, l2, l1)
        st.session_state.update(marks=marks, mapping=mapping, co_df=co_df, po_df=po_df)
        st.session_state.context = (
            f"Target: {target_pct}% of {max_marks:g}; level thresholds L3>={l3}%, L2>={l2}%, L1>={l1}%.\n"
            f"CO attainment:\n{co_df.to_string()}\n\nCO-PO mapping:\n{mapping.to_string()}\n\n"
            f"PO attainment:\n{po_df.to_string()}")
        st.session_state.history = []
        if api_key:
            client = genai.Client(api_key=api_key)
            st.session_state.history.append({"role": "user", "content":
                "Please greet me, summarise the CO and PO attainment, highlight weak outcomes "
                "and suggest remedial actions."})
            with st.spinner("Preparing a friendly summary…"):
                st.session_state.history.append({"role": "assistant", "content":
                    gemini_reply(client, model_name, st.session_state.history, st.session_state.context)})
    except Exception as e:
        st.error(f"Something went wrong while processing: {e}")

if st.session_state.get("co_df") is not None:
    st.subheader("CO attainment")
    st.dataframe(st.session_state.co_df, use_container_width=True)
    st.subheader("PO attainment")
    st.dataframe(st.session_state.po_df, use_container_width=True)
    st.bar_chart(st.session_state.po_df["PO attainment (0-3)"])
    out = io.BytesIO()
    with pd.ExcelWriter(out) as xw:
        st.session_state.co_df.to_excel(xw, sheet_name="CO")
        st.session_state.po_df.to_excel(xw, sheet_name="PO")
        st.session_state.mapping.to_excel(xw, sheet_name="Mapping")
    st.download_button("⬇️ Download results (.xlsx)", out.getvalue(), "co_po_attainment.xlsx")

    st.subheader("💬 Chat with the agent")
    if not api_key:
        st.info("Enter your Gemini API key in the sidebar to enable the chat assistant.")
    for m in st.session_state.history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if api_key and (q := st.chat_input("Ask about CO/PO results, e.g. 'Why is PO5 low?'")):
        st.session_state.history.append({"role": "user", "content": q})
        try:
            client = genai.Client(api_key=api_key)
            reply = gemini_reply(client, model_name, st.session_state.history, st.session_state.context)
        except Exception as e:
            reply = f"Sorry, I couldn't reach Gemini ({e}). Please check the key/model name and try again 🙏"
        st.session_state.history.append({"role": "assistant", "content": reply})
        st.rerun()
