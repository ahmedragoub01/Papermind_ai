# PaperMind AI — Adaptive PDF Study Guide

PaperMind uses **Docling** to extract a PDF locally and **Groq** to classify the subject, choose appropriate visual formats, and create detailed notes and revision cards.

It does not use one fixed summary template. The model chooses from visual forms such as concept maps, timelines, process flows, comparison tables, argument maps, equation steps, and cycles depending on the actual document.

## What the MVP includes

- PDF upload in a Streamlit web app
- Local PDF parsing and Markdown extraction with Docling
- Chunk-by-chunk fact extraction for longer files, with automatic split-and-retry when Groq returns invalid/truncated JSON
- Adaptive subject detection and visual selection with Groq
- Visuals, section-by-section mini-paragraphs, key details, definitions, evidence, and review cards
- Markdown and JSON downloads
- Extracted-source preview for verification

## Requirements

- Python 3.11 recommended (3.10+ required by current Docling releases)
- Internet for first-time Docling model downloads and Groq API calls
- A Groq API key
- Roughly 4–8 GB of free RAM is a practical starting point for local document conversion; requirements vary with PDF and platform

## Setup

Clone the repository and move into the project directory:

```bash
git clone https://github.com/ahmedragoub01/Papermind_ai.git
cd Papermind_ai
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your real key, or simply paste the key into the app's sidebar. Do not commit `.env` to GitHub.

```powershell
streamlit run app.py
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your Groq API key
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## First demo

Use a text-based PDF with around 5–25 pages. First Docling use may download and cache local models, so the first run can be slower than later runs. Scanned PDFs, image-only pages, unusual equations, and complicated tables may need OCR or extra validation.

## Data flow and privacy

- **Local:** Docling PDF conversion runs on your computer.
- **Remote:** Extracted text and chunk notes are sent to Groq for generation. Do not use confidential documents unless this is permitted by your data-handling requirements.
- The API key is not written into the project files by the app. The sidebar input is held by Streamlit during the session; alternatively, `.env` is read locally and should remain untracked.

## Important MVP limitations

- The app processes up to 160,000 extracted characters in this first version; if a PDF is longer, it warns that later content may be omitted.
- Extraction uses smaller chunks and constrains the amount of JSON requested per chunk. If Groq rejects a generated JSON response, PaperMind automatically splits that excerpt and retries up to a few levels. The final visual-selection request uses a compact outline rather than resending all detailed notes, reducing Groq 413/TPM errors. Extremely long or technically dense documents may still need to be split manually.
- Page-level citations aren't shown yet; notes use section/chunk context instead. Don't treat AI-generated notes as a substitute for checking the source.
- The app aims to preserve important information with chunk-level extraction, but no summarizer can guarantee that every detail is preserved. Check critical results, formulas, quotations, and interpretations against the original PDF.
- Custom image illustrations and OCR-specific tuning are intentionally left out to keep the first version small.

## Common fixes

- **Model response is invalid JSON (`json_validate_failed`):** PaperMind automatically retries a failed excerpt by splitting it into smaller pieces. If it still fails, rerun once or test a shorter/text-based PDF.
- **`ModuleNotFoundError`:** activate `.venv` and rerun `pip install -r requirements.txt`.
- **Groq authentication/model error:** verify the API key and current model availability in the Groq Console; change the model ID in the sidebar if needed.
- **Docling first run seems stuck:** initial model downloads and cache creation can take a while; make sure internet access is available.
- **PDF extracts little/no text:** it may be image-only or scanned. Try a text-based PDF first.
- **Groq `413 Request too large` / TPM error:** this means the prompt plus requested completion exceeds the model's per-minute token request limit; waiting and retrying the exact same request will not fix it. The app now dynamically caps the final completion budget to leave headroom under the common 8K TPM limit. If a very long document still fails, upload a shorter PDF or split it into parts. Switching between `openai/gpt-oss-20b` and `openai/gpt-oss-120b` may not help if both have the same TPM limit for your tier.

## Stack

- [Docling](https://docling-project.github.io/docling/getting_started/quickstart/)
- [Groq models](https://console.groq.com/docs/models)
- [Groq structured/JSON outputs](https://console.groq.com/docs/structured-outputs)
- Streamlit

## Project structure

```text
Papermind_ai/
├── app.py              # Streamlit app, Docling PDF extraction, and Groq adaptive study-guide pipeline
├── requirements.txt    # Python dependencies
├── .env.example        # Sample environment variables (GROQ_API_KEY, GROQ_MODEL)
├── .gitignore          # Git ignore rules for secrets, venvs, caches, and OS files
├── LICENSE             # MIT License
└── README.md           # Documentation and setup guide
```

## License

This project is licensed under the [MIT License](LICENSE).
