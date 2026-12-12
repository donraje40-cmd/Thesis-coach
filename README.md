# 🎓 Thesis & Research Interview Coach

Streamlit app that turns your thesis + papers into a full interview-prep kit, a spoken-English
training studio, and a voice-enabled mock interviewer (Gemini 2.5 Flash / Pro).

## 1. Requirements
- Python **3.10+** (3.11 recommended)
- A free Gemini API key: https://aistudio.google.com/apikey
- Internet connection (Gemini, Google Search grounding and gTTS all need it)
- A microphone + Chrome/Edge/Firefox (for voice features)

## 2. Install

```bash
# 1) go to the project folder
cd thesis-coach

# 2) create a virtual environment
python -m venv .venv

# 3) activate it
#    macOS / Linux:
source .venv/bin/activate
#    Windows (PowerShell):
.venv\Scripts\Activate.ps1
#    Windows (cmd):
.venv\Scripts\activate.bat

# 4) install dependencies
pip install -r requirements.txt
```

## 3. Set your API key (pick one)

**Option A – paste it in the sidebar** when the app opens (easiest).

**Option B – environment variable** (auto-filled in the sidebar):

```bash
# macOS / Linux
export GEMINI_API_KEY="your-key-here"
# Windows PowerShell
$env:GEMINI_API_KEY="your-key-here"
```

## 4. Run

```bash
streamlit run app.py
```

It opens at http://localhost:8501. Microphone recording works on `localhost` or HTTPS only.

## 5. How to use
1. Paste your API key and upload your thesis + supporting PDFs in the sidebar.
2. Wait ~1-2 minutes while the 6 prep tabs are generated.
3. Study the tabs, then practise in **Tab 6 → Voice Fumble & Fluency Coach**.
4. Click **Start mock interview**. Answer by typing or recording. Use the action chips.
5. Click **Export Study Kit** any time to download everything as Markdown.

## 6. Tips
- Use text-based PDFs. Scanned PDFs need OCR first (the app warns you).
- If your key has no Gemini 2.5 Pro quota, the app silently falls back to Flash.
- Changing persona or support level does not regenerate tabs; click **Regenerate all prep tabs**.
- For daily practice: record one 30-60 second answer in the Voice Coach, listen to the smoother
  version, then shadow it out loud.

## 7. Troubleshooting
| Problem | Fix |
|---|---|
| `st.audio_input` not found | `pip install -U streamlit` (needs 1.40+) |
| 429 / quota errors | Wait a minute, or turn off "Use Pro" and Google Search grounding |
| No sound from gTTS | Check internet connection; gTTS calls Google's online TTS |
| Mic button missing | Open via `localhost` or HTTPS and allow microphone permission |
| API key invalid | Re-create it at aistudio.google.com/apikey |
