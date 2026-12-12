# Website Summarizer & LLM Experiment Workbench

Build and benchmark a website summarizer running across **Cloud APIs** (Google AI Studio **Gemini** or **Groq**), **Local Models** (**Ollama**), and the **5 free web chat UIs** (**ChatGPT, Gemini, Claude, Meta AI, and Perplexity**), with exact token accounting via **`tiktoken`**.

## What This Measures
1. **HTML Boilerplate vs Clean Content (`tiktoken`)**: How many tokens are wasted on `<script>`, `<style>`, `<nav>`, and `<footer>` tags vs extracted article text.
2. **Prompts (`src/prompts.py`)**: How 6 prompt strategies (`tldr`, `bullets`, `executive`, `eli5`, `json_structured`, `strict_grounded`) alter output length, compression ratio, keyword retention, and schema/format compliance.
3. **Temperature (`0.0` → `1.2`)**: How temperature alters lexical diversity (Type-Token Ratio), repeatability across runs (pairwise Jaccard similarity), and adherence to strict formatting.
4. **Token Budgets**: How input truncation (`max_input_tokens`) and output limits (`max_output_tokens` / `num_predict`) affect fact retention, completeness, latency, and tokens/sec, comparing `tiktoken` counts with provider-reported token counts.
5. **Cloud vs Local vs 5 Free Web Models**: Side-by-side comparison of local Ollama vs Gemini/Groq APIs, plus standardized copy-paste prompt packs and scoring for ChatGPT, Gemini, Claude, Meta AI, and Perplexity.

## Quick Setup

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure a free Cloud API key (.env)
Copy-Item .env.example .env
# Edit .env and add GEMINI_API_KEY (https://aistudio.google.com/apikey)
# or GROQ_API_KEY (https://console.groq.com/keys)

# 3. Pull a fast local model in Ollama
ollama pull llama3.2:3b

# 4. Verify environment
python cli.py check
```

## Usage

### Launch the Interactive Web Workbench
```powershell
python cli.py serve
# Open http://127.0.0.1:8765
```

### Run CLI Side-by-Side Summary
```powershell
python cli.py summarize https://en.wikipedia.org/wiki/Large_language_model --providers ollama:llama3.2:3b,gemini:gemini-2.5-flash --prompt bullets --temperature 0.3
```

### Run Controlled Prompt / Temperature / Token Experiments
```powershell
python cli.py experiment https://en.wikipedia.org/wiki/Large_language_model --providers ollama:llama3.2:3b,gemini:gemini-2.5-flash
```
Outputs are saved to `results/` as `.json`, `.csv`, and a Markdown report (`report_*.md`).

### Benchmark Free Web Versions (ChatGPT, Gemini, Claude, Meta AI, Perplexity)
```powershell
python cli.py web-pack https://en.wikipedia.org/wiki/Large_language_model --prompt bullets --max-input-tokens 2000
# Paste the generated prompt into all 5 web UIs, fill in results/web_models_responses.json, then score:
python cli.py web-score results/web_models_responses.json
```
