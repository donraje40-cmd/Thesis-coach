"""
AI Thesis & Research Paper Interview Coach
Streamlit + pypdf + gTTS + google-genai (Gemini 2.5 Flash / Pro)

Run:  streamlit run app.py
"""
import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS
from pydantic import BaseModel
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
FLASH = "gemini-2.5-flash"
PRO = "gemini-2.5-pro"
MAX_DOC_CHARS = 900_000  # ~225k tokens, well inside Gemini's 1M context

PERSONAS = {
    "Friendly HR / Recruiter": (
        "You are a warm, friendly HR recruiter / talent partner. You focus on clarity, "
        "impact, motivation and storytelling. You ask 'why does this matter?', 'what was "
        "your personal contribution?' and 'how would you explain this to a non-expert?'. "
        "You are encouraging but still probe vague answers."
    ),
    "Senior Industry Hiring Manager": (
        "You are a senior industry hiring manager (engineering/business lead). You focus on "
        "practical application, trade-offs, scalability, cost, deployment risks and business "
        "value. You ask 'how would this work in production?', 'what are the trade-offs?' and "
        "'what would you do with 10x the data or users?'."
    ),
    "Strict PhD Defense Committee": (
        "You are a strict PhD defense committee member. You focus on methodological flaws, "
        "statistical validity, sampling, baselines, ablations, assumptions, edge cases, "
        "reproducibility and foundational theory. You are rigorous, precise and unafraid to "
        "challenge weak reasoning."
    ),
}

SUPPORT_LEVELS = {
    "Gentle & Encouraging": (
        "Spoken-English support: GENTLE. Start fluency comments with something positive. "
        "Point out at most two fluency issues per answer, phrased kindly, with one easy fix each."
    ),
    "Balanced Fluency + Technical": (
        "Spoken-English support: BALANCED. Give equal weight to technical content and spoken "
        "fluency. Name fillers, repetitions and lost-flow moments, and give one concrete fix."
    ),
    "Strict Clarity & Pacing": (
        "Spoken-English support: STRICT. Be direct and specific about every filler word, "
        "repetition, run-on sentence, unclear structure and pacing problem. Demand a tighter "
        "structure (point -> reason -> example)."
    ),
}

CHIPS = {
    "🎯 Ask me a tough follow-up question": (
        "Ask me one tough follow-up question based on my previous answer and a specific "
        "claim, table or method in my documents."
    ),
    "👶 Explain that concept simply + where it comes from": (
        "Pause the interview. Take the concept we were just discussing, explain it simply in "
        "plain words, cite the exact [Document - Page X] where it appears in my papers, use "
        "Google Search to explain its origin/foundational theory, then ask if I'm ready to resume."
    ),
    "🗣️ Fix my spoken English & fumbling on my last reply": (
        "Analyse my last reply for spoken-English problems (fillers, repetition, lost flow, "
        "awkward phrasing). If it was a voice answer, comment on pacing and clarity too. "
        "Then give a smoother, natural spoken version I can practise aloud. Don't ask a new "
        "interview question yet."
    ),
    "📊 Grade my last answer (Score /10 + Ideal Answer)": (
        "Grade my last answer: give a score out of 10, what was good, what was missing, and "
        "write an ideal spoken-style answer I could have given. Don't ask a new question yet."
    ),
}

VOICE_PROMPTS = [
    "Tell me about your thesis.",
    "What problem does your research solve, and why does it matter?",
    "Walk me through your methodology.",
    "What are the key results of your work?",
    "What is the biggest limitation of your research?",
    "How could your work be used in industry?",
    "Why did you choose this approach over alternatives?",
]

TAB_NAMES = [
    "1️⃣ Brief & Pitches",
    "2️⃣ Where Is This From?",
    "3️⃣ Attack Points",
    "4️⃣ Industry Bridge",
    "5️⃣ Flashcards",
    "6️⃣ Spoken English Studio",
]


class Flashcard(BaseModel):
    question: str
    answer: str
    citation: str


# ----------------------------------------------------------------------------
# Helpers: PDF, Gemini, TTS
# ----------------------------------------------------------------------------
def parse_pdfs(files):
    """Return (tagged_text, stats, warnings). Every page is prefixed [Doc - Page X]."""
    chunks, stats, warnings = [], [], []
    for f in files:
        name = re.sub(r"\.pdf$", "", f.name, flags=re.I)
        try:
            reader = PdfReader(io.BytesIO(f.getvalue()))
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Could not read **{f.name}**: {e}")
            continue
        empty_pages = 0
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception:  # noqa: BLE001
                text = ""
            if not text:
                empty_pages += 1
                continue
            chunks.append(f"[{name} - Page {i}]\n{text}")
        stats.append((name, len(reader.pages)))
        if empty_pages and empty_pages >= len(reader.pages) * 0.5:
            warnings.append(
                f"**{f.name}**: {empty_pages}/{len(reader.pages)} pages had no extractable text "
                "(scanned PDF?). Run OCR on it first for good results."
            )
    text = "\n\n".join(chunks)
    if len(text) > MAX_DOC_CHARS:
        text = text[:MAX_DOC_CHARS]
        warnings.append("Documents were very long and were truncated to fit the model context.")
    return text, stats, warnings


def sources_from(resp):
    out, seen = [], set()
    try:
        chunks = resp.candidates[0].grounding_metadata.grounding_chunks or []
        for c in chunks:
            if c.web and c.web.uri and c.web.uri not in seen:
                seen.add(c.web.uri)
                out.append((c.web.title or c.web.uri, c.web.uri))
    except Exception:  # noqa: BLE001
        pass
    return out


def call_gemini(api_key, contents, system, model=FLASH, search=False, schema=None, temperature=0.7):
    """Call Gemini with retries; Pro automatically falls back to Flash if unavailable."""
    client = genai.Client(api_key=api_key)
    cfg = {"system_instruction": system, "temperature": temperature}
    if search:
        cfg["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    if schema is not None:  # NOTE: JSON mode cannot be combined with Google Search
        cfg["response_mime_type"] = "application/json"
        cfg["response_schema"] = schema
    config = types.GenerateContentConfig(**cfg)

    models = [model] + ([FLASH] if model == PRO else [])
    last = None
    for m in models:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=m, contents=contents, config=config)
                return (resp.text or ""), sources_from(resp)
            except Exception as e:  # noqa: BLE001
                last, s = e, str(e)
                if m == PRO and ("RESOURCE_EXHAUSTED" in s or "429" in s) and attempt == 0:
                    break  # likely no Pro quota on this key -> fall back to Flash
                if any(c in s for c in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    time.sleep(2 * (attempt + 1))
                    continue
                if "404" in s or "NOT_FOUND" in s:
                    break
                raise
    raise last


def parse_json_list(text):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = t.find("["), t.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON array found")
    return json.loads(t[start : end + 1])


def clean_for_tts(text):
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)  # drop [Doc - Page X] tags
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1500]


@st.cache_data(show_spinner=False)
def tts_bytes(text, slow, tld):
    text = clean_for_tts(text)
    if not text:
        return None
    try:
        buf = io.BytesIO()
        gTTS(text=text, lang="en", slow=slow, tld=tld).write_to_fp(buf)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def extract_next_question(text):
    m = re.search(r"Next question\s*\n+(.*)$", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    paras = [p for p in text.split("\n\n") if p.strip()]
    return paras[-1] if paras else text


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
def doc_system(docs_text, extra=""):
    return (
        "You are an expert academic and interview coach. The user's thesis and research papers "
        "are below. Every page starts with a tag like [Document Name - Page X]. When you refer to "
        "a claim, number, table or method, cite it with the exact tag format [Document Name - Page X]. "
        "Never invent page numbers or results that are not in the text.\n\n"
        "=== USER DOCUMENTS START ===\n"
        f"{docs_text}\n"
        "=== USER DOCUMENTS END ===\n\n"
        f"{extra}"
    )


def spoken_style_note(level):
    return (
        "The user reads English well but fumbles when speaking aloud. Write in short, natural, "
        "conversational sentences (contractions are fine). No stiff textbook language.\n"
        + SUPPORT_LEVELS[level]
    )


def build_tasks(level, persona):
    note = spoken_style_note(level)
    tasks = {
        "brief": dict(
            model=PRO,
            search=False,
            prompt=(
                "Create an EASY BRIEF and MULTI-LENGTH PITCHES of the user's main thesis (use the "
                "supporting papers for context).\n\n"
                "## Plain-English Breakdown\n"
                "### Core Problem\n### Methodology\n### Key Results (with exact numbers and [Doc - Page X])\n### Limitations\n\n"
                "## 'Tell me about your thesis' scripts (written to be SPOKEN aloud)\n"
                "### 🕐 60-Second Elevator Pitch (~150 words)\n"
                "### 🕒 3-Minute Standard Answer (~450 words)\n"
                "### 🕙 10-Minute Deep Dive (~1500 words, with clear section signposts like "
                "'First... Next... Finally...')\n\n"
                f"{note}"
            ),
        ),
        "concepts": dict(
            model=FLASH,
            search=True,
            prompt=(
                "Extract the TOP 10 core concepts, algorithms, datasets, metrics or formulas from the "
                "user's documents. Use Google Search to verify each one's historical/academic origin "
                "(who introduced it, roughly when, and why it's used).\n"
                "Return ONLY a valid JSON array (no markdown fences, no commentary) of exactly 10 "
                "objects with these string keys: \"concept\", \"location\" (exact [Document - Page X] "
                "tag), \"explanation\" (simple, intuitive, 2-3 sentences), \"origin\" (who/when/why "
                "invented), \"why_used\" (why it's used in this research)."
            ),
        ),
        "attacks": dict(
            model=PRO,
            search=True,
            prompt=(
                "Identify the 6 BIGGEST weak spots, hidden assumptions, or missing edge cases in the "
                "user's research that a tough interviewer would attack. For each, write:\n"
                "### Attack Point N: <title>\n"
                "- **Where it shows up:** [Doc - Page X]\n"
                "- **How the interviewer might ask it:** (one realistic question)\n"
                "- **Why it's a weakness:** (1-2 sentences)\n"
                "- **🛡️ How to Defend This:** (a concrete answer strategy + a short spoken-style "
                "sample answer)\n\n"
                f"Rigor level: {PERSONAS[persona]}\n{note}"
            ),
        ),
        "bridge": dict(
            model=FLASH,
            search=True,
            prompt=(
                "Create an INDUSTRY & REAL-WORLD BRIDGE ('So what?') for this research. Use Google "
                "Search to connect it to current industry trends. Include:\n"
                "## Real-World Value (business/engineering impact in plain words)\n"
                "## 4-5 Potential Commercial Use Cases (who would pay, and why)\n"
                "## How to Scale It in Production (data, infra, monitoring, cost, risks)\n"
                "## Current Industry Trends This Connects To\n"
                "## 'So what?' Answer Script (a 45-second spoken answer)\n\n"
                f"{note}"
            ),
        ),
        "flashcards": dict(
            model=FLASH,
            search=False,
            schema=list[Flashcard],
            prompt=(
                "Create exactly 10 active-recall flashcards that test the user's EXACT numbers, "
                "metrics, definitions, dataset sizes, hyperparameters and key facts from their "
                "documents. 'question' = front of card, 'answer' = concise answer, 'citation' = "
                "exact [Document - Page X] tag."
            ),
        ),
        "spoken": dict(
            model=FLASH,
            search=False,
            prompt=(
                "Create SPOKEN ANSWER TEMPLATES for someone who reads English well but fumbles "
                "speaking. Convert the most complex parts of the thesis into natural speaking chunks.\n\n"
                "## 🗣️ Spoken Chunks (6-8)\n"
                "For each complex idea: a title, then a 2-4 sentence conversational version a person "
                "would actually say out loud (no textbook sentences), with [Doc - Page X].\n\n"
                "## 🚀 Smooth Sentence Starters\n(12 starters grouped by purpose: opening, explaining, "
                "giving results, admitting limits, buying thinking time)\n\n"
                "## 🧘 Calm Recovery Phrases\n(12 phrases for when you lose your train of thought, "
                "e.g. 'Let me phrase that more clearly...', 'To put that simply...')\n\n"
                "## ✂️ Anti-Fumble Rules\n(6 short rules, e.g. one idea per sentence, pause instead of 'um')\n\n"
                f"{note}"
            ),
        ),
        "drillplan": dict(
            model=FLASH,
            search=False,
            prompt=(
                "Create a 2-MONTH (8-week) SPOKEN FLUENCY DRILL PLAN for this person's interview. "
                "They understand written English well but fumble speaking. Progress from 30-second "
                "spoken explanations to full mock answers. For each week give: Goal, 4-5 daily "
                "10-20 minute drills (use the user's REAL thesis topics), a success check, and one "
                "tip. Include shadowing, record-and-review, 'explain it to a friend', timed answers, "
                "and Q&A under pressure. Finish with a final-week checklist.\n\n"
                f"{note}"
            ),
        ),
    }
    return tasks


def run_task(api_key, docs_text, task, use_search, system_extra):
    system = doc_system(docs_text, system_extra)
    text, srcs = call_gemini(
        api_key,
        task["prompt"],
        system,
        model=task["model"],
        search=bool(task.get("search")) and use_search,
        schema=task.get("schema"),
        temperature=0.5 if task.get("schema") else 0.7,
    )
    return text, srcs


def generate_all(api_key, docs_text, level, persona, use_search, progress):
    tasks = build_tasks(level, persona)
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(run_task, api_key, docs_text, t, use_search, ""): k for k, t in tasks.items()}
        done = 0
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                text, srcs = fut.result()
                if k == "concepts":
                    try:
                        results[k] = {"data": parse_json_list(text), "sources": srcs}
                    except Exception:  # noqa: BLE001
                        results[k] = {"raw": text, "sources": srcs}
                elif k == "flashcards":
                    try:
                        results[k] = {"data": parse_json_list(text), "sources": srcs}
                    except Exception:  # noqa: BLE001
                        results[k] = {"raw": text, "sources": srcs}
                else:
                    results[k] = {"text": text, "sources": srcs}
            except Exception as e:  # noqa: BLE001
                errors[k] = str(e)
            done += 1
            progress(done, len(tasks), k)
    return results, errors


def interviewer_system(docs_text, persona, level, use_search):
    rules = f"""
{PERSONAS[persona]}

{SUPPORT_LEVELS[level]}

You are running a realistic MOCK INTERVIEW about the user's thesis/research papers.

STRICT RULES
1. Ask ONE detailed question at a time. Never list multiple questions.
2. Base every question strictly on specific claims, tables, numbers or methods in the documents
   and mention the source as [Document - Page X].
3. After EVERY answer the user gives, reply in exactly this format:

### 📋 Feedback Box
- ✅ **What was good:** ...
- ⚠️ **What was missing:** ...
- 🔢 **Score:** X/10
- 🗣️ **Fluency tip:** (only when the answer was spoken/audio, or when the user's wording shows spoken-style problems; one practical tip)

### 🎤 Next question
<exactly one question>

4. If the user's answer arrives as AUDIO, listen to it: judge content AND clarity, pacing, filler
   words, repetition and lost flow. Begin the feedback with a one-line "**What I heard:**" summary.
5. If the user asks "Where is this from?" or "Explain this": PAUSE the interview. Cite the exact
   page from their PDF, {"use Google Search to explain the foundational theory/origin" if use_search else "explain the foundational theory/origin"} in simple words,
   then ask whether they're ready to resume. Do not ask an interview question in that reply.
6. If the user asks for grading, fluency fixing, or a simpler explanation via a button, do exactly
   that and skip the Feedback Box/Next question unless they ask to continue.
7. Keep a professional but human tone. Be concise: feedback boxes should be short.
"""
    return doc_system(docs_text, rules)


def build_contents(messages, audio_keep=3):
    audio_idx = [i for i, m in enumerate(messages) if m.get("audio_in")][-audio_keep:]
    contents = []
    for i, m in enumerate(messages):
        role = "user" if m["role"] == "user" else "model"
        parts = []
        if m.get("audio_in"):
            if i in audio_idx:
                parts.append(types.Part.from_bytes(data=m["audio_in"], mime_type="audio/wav"))
                parts.append(types.Part.from_text(text="(This is my spoken answer. Evaluate it.)"))
            else:
                parts.append(types.Part.from_text(text="[Earlier spoken answer - audio not retained]"))
        if m.get("prompt"):
            parts.append(types.Part.from_text(text=m["prompt"]))
        elif m.get("content") and not m.get("audio_in"):
            parts.append(types.Part.from_text(text=m["content"]))
        if not parts:
            parts.append(types.Part.from_text(text="(empty)"))
        contents.append(types.Content(role=role, parts=parts))
    return contents


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def build_export():
    g = st.session_state.gen
    out = ["# 🎓 Thesis Interview Study Kit\n"]

    def add_text(title, key):
        if key in g and g[key].get("text"):
            out.append(f"\n## {title}\n\n{g[key]['text']}\n")

    add_text("Easy Brief & Pitches", "brief")
    c = g.get("concepts", {})
    out.append("\n## Where Is This From? (Concept & Origin Tracer)\n")
    if c.get("data"):
        for i, it in enumerate(c["data"], 1):
            out.append(
                f"\n### {i}. {it.get('concept','')}\n- **Location:** {it.get('location','')}\n"
                f"- **Explanation:** {it.get('explanation','')}\n- **Origin:** {it.get('origin','')}\n"
                f"- **Why used here:** {it.get('why_used','')}\n"
            )
    elif c.get("raw"):
        out.append(c["raw"])
    add_text("Attack Points & Defense Strategy", "attacks")
    add_text("Industry & Real-World Bridge", "bridge")

    out.append("\n## Flashcards\n")
    for i, card in enumerate(g.get("flashcards", {}).get("data", []) or []):
        status = st.session_state.fc_status.get(i, "not reviewed")
        out.append(
            f"\n**Q{i+1}. {card['question']}**\n\n- A: {card['answer']}  _({card['citation']})_\n"
            f"- Status: **{status}**\n"
        )

    add_text("Spoken Answer Templates", "spoken")
    add_text("2-Month Spoken Fluency Drill Plan", "drillplan")

    if st.session_state.voice_log:
        out.append("\n## Voice Coach Sessions\n")
        for n, v in enumerate(st.session_state.voice_log, 1):
            out.append(f"\n### Session {n}: {v['prompt']}\n\n{v['feedback']}\n")
            if v.get("smooth"):
                out.append(f"\n**Smoother spoken version:** {v['smooth']}\n")

    out.append("\n## Mock Interview Transcript\n")
    for m in st.session_state.messages:
        if m.get("hidden"):
            continue
        who = "🎤 Interviewer" if m["role"] == "assistant" else "🙋 Me"
        out.append(f"\n**{who}:**\n\n{m['content']}\n")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Thesis Interview Coach", page_icon="🎓", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 14px;
       background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 60%,#db2777 100%); color: white; margin-bottom: 1rem;}
.hero h1 {margin: 0; font-size: 1.8rem; color: white;}
.hero p {margin: .3rem 0 0 0; opacity: .92;}
div[data-testid="stButton"] button {border-radius: 10px;}
@media (max-width: 640px) {
  .block-container {padding: 0.8rem 0.6rem 5rem 0.6rem;}
  .hero {padding: .8rem 1rem;}
  .hero h1 {font-size: 1.25rem;}
  .hero p {font-size: .85rem;}
  div[data-testid="stButton"] button {min-height: 3rem; font-size: 1rem;}
}
</style>
<div class="hero"><h1>🎓 Thesis & Research Interview Coach</h1>
<p>Master your papers • Speak with confidence • Practise with a realistic AI interviewer</p></div>
""",
    unsafe_allow_html=True,
)

# --- session state ---
defaults = dict(
    docs_text="",
    docs_hash=None,
    doc_stats=[],
    gen={},
    gen_errors={},
    messages=[],
    fc_status={},
    fc_flipped=set(),
    voice_log=[],
    mic_n=0,
)
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- sidebar ---
with st.sidebar:
    st.header("⚙️ Controls")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input("Gemini API Key", value=env_key, type="password", help="Get one free at aistudio.google.com/apikey")
    api_key = (api_key or "").strip().strip('"').strip("'")  # remove stray spaces/quotes from phone keyboards
    if api_key and st.button("🔑 Test my API key", use_container_width=True):
        try:
            genai.Client(api_key=api_key).models.generate_content(model=FLASH, contents="Reply with OK")
            st.success("Key works ✅")
        except Exception as e:  # noqa: BLE001
            st.error(f"Key problem: {str(e)[:250]}")

    files = st.file_uploader("📚 Upload thesis + research papers (PDF)", type="pdf", accept_multiple_files=True)

    persona = st.selectbox("🎭 Interviewer persona", list(PERSONAS.keys()))
    level = st.selectbox("🗣️ Spoken English support level", list(SUPPORT_LEVELS.keys()), index=1)
    use_search = st.toggle("🌐 Live Google Search grounding", value=True)
    use_pro_chat = st.toggle("🧠 Use Gemini 2.5 Pro for interview (smarter, slower)", value=False)
    read_aloud = st.toggle("🔊 Read interviewer questions aloud", value=False)
    accent = st.selectbox("Voice accent", {"US English": "com", "British English": "co.uk", "Indian English": "co.in"}.keys(), index=0)
    tld = {"US English": "com", "British English": "co.uk", "Indian English": "co.in"}[accent]
    slow_tts = st.checkbox("Slow speech (for shadowing practice)", value=False)

    regenerate = st.button("🔄 Regenerate all prep tabs", use_container_width=True, disabled=not files)

    st.divider()
    if st.session_state.gen or st.session_state.messages:
        st.download_button(
            "📥 Export Study Kit (.md)",
            data=build_export(),
            file_name="thesis_study_kit.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.caption("Study Kit export appears once content is generated.")

# --- process uploads ---
if files:
    h = hashlib.md5(b"".join(f.getvalue() for f in files)).hexdigest()
    if h != st.session_state.docs_hash or regenerate:
        if not api_key:
            st.warning("Enter your Gemini API key in the sidebar to start.")
        else:
            with st.status("📖 Reading PDFs...", expanded=True) as status:
                text, stats, warns = parse_pdfs(files)
                for w in warns:
                    st.warning(w)
                if not text:
                    status.update(label="No readable text found", state="error")
                    st.stop()
                st.write("✅ " + ", ".join(f"{n} ({p} pages)" for n, p in stats))
                st.session_state.docs_text = text
                st.session_state.doc_stats = stats
                st.session_state.docs_hash = h
                st.session_state.fc_status = {}
                st.session_state.fc_flipped = set()
                bar = st.progress(0.0, text="Generating your 6 prep tabs...")

                def progress(done, total, key):
                    bar.progress(done / total, text=f"Generated {key} ({done}/{total})")

                try:
                    gen, errs = generate_all(api_key, text, level, persona, use_search, progress)
                except Exception as e:  # noqa: BLE001
                    gen, errs = {}, {"all": str(e)}
                st.session_state.gen = gen
                st.session_state.gen_errors = errs
                status.update(
                    label="✅ Prep tabs ready" if not errs else "⚠️ Finished with some errors",
                    state="complete" if not errs else "error",
                )
else:
    st.info("👈 Add your Gemini API key and upload your thesis (and supporting papers) as PDFs to begin.")

for k, e in st.session_state.gen_errors.items():
    st.error(f"Could not generate **{k}**: {e[:300]}")


def show_sources(key):
    srcs = st.session_state.gen.get(key, {}).get("sources") or []
    if srcs:
        with st.expander("🔎 Web sources used"):
            for t, u in srcs[:10]:
                st.markdown(f"- [{t}]({u})")


# --- dashboard tabs ---
gen = st.session_state.gen
if st.session_state.docs_text:
    tabs = st.tabs(TAB_NAMES)

    # Tab 1
    with tabs[0]:
        if "brief" in gen:
            st.markdown(gen["brief"]["text"])
            txt = gen["brief"]["text"]
            m = re.search(r"60-Second.*?\n(.*?)(?=\n###|\Z)", txt, re.S | re.I)
            if m and st.button("🔊 Listen to the 60-second pitch"):
                audio = tts_bytes(m.group(1), slow_tts, tld)
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.warning("Text-to-speech failed (gTTS needs internet access).")
        else:
            st.info("Not generated yet.")

    # Tab 2
    with tabs[1]:
        c = gen.get("concepts")
        if c and c.get("data"):
            for i, it in enumerate(c["data"], 1):
                with st.expander(f"{i}. {it.get('concept','')}  —  {it.get('location','')}"):
                    st.markdown(f"**📍 Location:** `{it.get('location','')}`")
                    st.markdown(f"**💡 Simple explanation:** {it.get('explanation','')}")
                    st.markdown(f"**📜 Origin:** {it.get('origin','')}")
                    st.markdown(f"**🎯 Why it's used here:** {it.get('why_used','')}")
            show_sources("concepts")
        elif c and c.get("raw"):
            st.markdown(c["raw"])
            show_sources("concepts")
        else:
            st.info("Not generated yet.")

    # Tab 3
    with tabs[2]:
        if "attacks" in gen:
            st.markdown(gen["attacks"]["text"])
            show_sources("attacks")
        else:
            st.info("Not generated yet.")

    # Tab 4
    with tabs[3]:
        if "bridge" in gen:
            st.markdown(gen["bridge"]["text"])
            show_sources("bridge")
        else:
            st.info("Not generated yet.")

    # Tab 5
    with tabs[4]:
        fc = gen.get("flashcards", {}).get("data")
        if fc:
            status = st.session_state.fc_status
            got = sum(1 for v in status.values() if v == "Got It")
            rev = sum(1 for v in status.values() if v == "Needs Review")
            c1, c2, c3 = st.columns(3)
            c1.metric("✅ Got It", got)
            c2.metric("🔁 Needs Review", rev)
            c3.metric("⬜ Not reviewed", len(fc) - got - rev)
            only_review = st.toggle("Show only 'Needs Review' cards")

            def flip(i):
                s = st.session_state.fc_flipped
                s.symmetric_difference_update({i})

            def mark(i, val):
                st.session_state.fc_status[i] = val
                st.session_state.fc_flipped.discard(i)

            for i, card in enumerate(fc):
                if only_review and status.get(i) != "Needs Review":
                    continue
                badge = {"Got It": "✅", "Needs Review": "🔁"}.get(status.get(i), "⬜")
                with st.container(border=True):
                    st.markdown(f"**{badge} Card {i+1}:** {card['question']}")
                    if i in st.session_state.fc_flipped:
                        st.success(f"{card['answer']}\n\n`{card['citation']}`")
                        b1, b2 = st.columns(2)
                        b1.button("✅ Got It", key=f"got_{i}", on_click=mark, args=(i, "Got It"), use_container_width=True)
                        b2.button("🔁 Needs Review", key=f"rev_{i}", on_click=mark, args=(i, "Needs Review"), use_container_width=True)
                    else:
                        st.button("🔄 Flip card", key=f"flip_{i}", on_click=flip, args=(i,))
        elif gen.get("flashcards", {}).get("raw"):
            st.markdown(gen["flashcards"]["raw"])
        else:
            st.info("Not generated yet.")

    # Tab 6
    with tabs[5]:
        sub1, sub2, sub3 = st.tabs(["🗣️ Spoken Templates", "🎙️ Voice Fumble & Fluency Coach", "📅 2-Month Drill Plan"])
        with sub1:
            if "spoken" in gen:
                st.markdown(gen["spoken"]["text"])
            else:
                st.info("Not generated yet.")

        with sub2:
            st.markdown("Pick a question, record yourself answering **out loud**, and get coaching.")
            choice = st.selectbox("Practice prompt", VOICE_PROMPTS + ["✏️ Custom prompt"])
            prompt_text = st.text_input("Your custom prompt") if choice.startswith("✏️") else choice
            rec = st.audio_input("🎤 Record your answer", key="coach_mic")
            if rec and prompt_text and st.button("🔍 Analyse my speaking", type="primary"):
                if not api_key:
                    st.error("Add your API key first.")
                else:
                    audio_bytes = rec.getvalue()
                    instr = f"""The interviewer asked: "{prompt_text}"
The attached audio is my spoken answer. {SUPPORT_LEVELS[level]}

Respond in this exact structure:
## ✅ What I communicated clearly
(content & meaning, checked against my documents; cite [Doc - Page X] where relevant)
## 🌀 Where I fumbled
(quote the exact filler words, repeated words, restarts, long pauses and lost-flow moments you hear; note pacing: too fast / too slow / uneven. Be honest if audio quality limits your judgment.)
## 🔧 Top 3 fixes for next time
## 🎯 Smoother natural spoken version
Write the improved answer in natural spoken style (short sentences, contractions, same meaning and facts as mine), wrapped EXACTLY like this:
<<<SMOOTH>>>
...text...
<<<END>>>"""
                    with st.spinner("Listening to your answer..."):
                        try:
                            text, _ = call_gemini(
                                api_key,
                                [types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"), instr],
                                doc_system(st.session_state.docs_text, "You are a supportive spoken-English and interview coach."),
                                model=FLASH,
                            )
                            m = re.search(r"<<<SMOOTH>>>(.*?)<<<END>>>", text, re.S)
                            smooth = m.group(1).strip() if m else ""
                            shown = re.sub(r"<<<SMOOTH>>>.*?<<<END>>>", "", text, flags=re.S).strip()
                            st.session_state.voice_log.append(
                                {"prompt": prompt_text, "feedback": shown, "smooth": smooth}
                            )
                            st.session_state.last_voice = (shown, smooth)
                        except Exception as e:  # noqa: BLE001
                            st.error(f"Analysis failed: {e}")
            if st.session_state.get("last_voice"):
                shown, smooth = st.session_state.last_voice
                st.markdown(shown)
                if smooth:
                    st.info(smooth)
                    audio = tts_bytes(smooth, slow_tts, tld)
                    if audio:
                        st.caption("🔊 Listen, then read it aloud (shadow it) yourself:")
                        st.audio(audio, format="audio/mp3")

        with sub3:
            if "drillplan" in gen:
                st.markdown(gen["drillplan"]["text"])
            else:
                st.info("Not generated yet.")

    # ------------------------------------------------------------------
    # Interview arena
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("🎤 Mock Interview Arena")

    def ask(user_msg):
        """Append user msg, call the interviewer, append reply."""
        st.session_state.messages.append(user_msg)
        system = interviewer_system(st.session_state.docs_text, persona, level, use_search)
        try:
            text, srcs = call_gemini(
                api_key,
                build_contents(st.session_state.messages),
                system,
                model=PRO if use_pro_chat else FLASH,
                search=use_search,
            )
        except Exception as e:  # noqa: BLE001
            st.session_state.messages.pop()
            st.error(f"Gemini error: {e}")
            return False
        if srcs:
            text += "\n\n**🔎 Sources:** " + " • ".join(f"[{t}]({u})" for t, u in srcs[:5])
        reply = {"role": "assistant", "content": text}
        if read_aloud:
            q = extract_next_question(text.split("**🔎 Sources:**")[0])
            reply["audio"] = tts_bytes(q, slow_tts, tld)
        st.session_state.messages.append(reply)
        return True

    if not api_key:
        st.warning("Add your API key to start the interview.")
    else:
        for m in st.session_state.messages:
            if m.get("hidden"):
                continue
            with st.chat_message("assistant" if m["role"] == "assistant" else "user"):
                if m.get("audio_in"):
                    st.audio(m["audio_in"], format="audio/wav")
                st.markdown(m["content"])
                if m.get("audio"):
                    st.audio(m["audio"], format="audio/mp3")

        if not st.session_state.messages:
            if st.button("▶️ Start mock interview", type="primary"):
                with st.spinner("The interviewer is preparing..."):
                    ok = ask(
                        {
                            "role": "user",
                            "content": "Begin the mock interview.",
                            "prompt": "Begin the mock interview. Greet me briefly (one sentence), then ask your first question. "
                            "Skip the Feedback Box this time.",
                            "hidden": True,
                        }
                    )
                if ok:
                    st.rerun()
        else:
            # chips
            chip_cols = st.columns(2)
            clicked = None
            for i, label in enumerate(CHIPS):
                if chip_cols[i % 2].button(label, key=f"chip_{i}", use_container_width=True):
                    clicked = label

            # voice answer
            with st.expander("🎙️ Answer by voice", expanded=False):
                mic = st.audio_input("Record your answer", key=f"mic_{st.session_state.mic_n}")
                send_voice = st.button("📤 Send recording", disabled=mic is None)

            typed = st.chat_input("Type your answer, or ask 'Where is this from?' / 'Explain this'...")

            new_msg = None
            if clicked:
                new_msg = {"role": "user", "content": clicked, "prompt": CHIPS[clicked]}
            elif send_voice and mic is not None:
                new_msg = {
                    "role": "user",
                    "content": "🎤 *(spoken answer)*",
                    "audio_in": mic.getvalue(),
                }
            elif typed:
                new_msg = {"role": "user", "content": typed}

            if new_msg:
                with st.spinner("Interviewer is thinking..."):
                    ok = ask(new_msg)
                if new_msg.get("audio_in"):
                    st.session_state.mic_n += 1
                if ok:
                    st.rerun()
