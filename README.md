# Research & Career Studio

Live app: [research-and-career-adviser.streamlit.app](https://research-and-career-adviser.streamlit.app/)
Source code: [rgb-alt/research-and-career-adviser](https://github.com/rgb-alt/research-and-career-adviser)

A Streamlit app with two tools: a **PDF chat** that answers questions about a reference document with page citations, and a **resume reviewer** that scores a resume for a target role. It supports three AI backends: OpenAI, Claude (Anthropic API), and a local Ollama server.

## Why use Research & Career Studio?

Reading a long PDF to find one answer is slow, and judging whether a resume fits a role is hard to do objectively. Research & Career Studio addresses both problems in one app:

- **Answers from a document, with page references.** You upload a text-based PDF, such as a research paper, report, manual, or policy, and ask questions in plain language. The app answers only from the most relevant passages and cites the page for each claim, so you can check the source quickly. If the document doesn't contain the answer, the app says so rather than guessing.
- **A consistent resume review.** The resume reviewer scores your resume against a fixed rubric for a target role (Data Analyst, Machine Learning Engineer, AI Engineer, or Data Engineer). It shows where your evidence is strongest, what gaps a recruiter or applicant tracking system might flag, and three prioritized fixes. Because the score comes from the same rubric each time, you can compare versions of your resume and see whether your changes help.
- **Honest rewrites.** The review prompt tells the model not to invent qualifications, metrics, or employers. When a number is missing, it uses a placeholder for you to fill in, so you don't end up with claims you can't back up in an interview.
- **Flexible privacy.** You can choose OpenAI or Claude, which send content to those providers, or a local Ollama server, where your data stays on your own machine.

### Who it's for

- Students and researchers who need to pull specific findings from papers or reports.
- Job seekers who want a structured, role-specific check on their resume before applying.
- Anyone who wants to try AI document Q&A without building it from scratch.

### What it doesn't do

- It doesn't work on scanned PDFs without OCR.
- The resume score indicates fit against this rubric. It doesn't predict hiring decisions.
- With the Claude backend, PDF search matches keywords rather than meaning, so questions that use different words from the document may retrieve weaker passages.

## Project files

| File | Purpose |
| --- | --- |
| `chat.py` | The entire Streamlit app: UI, PDF processing, retrieval, and resume review |
| `requirements.txt` | Dependencies: `streamlit`, `openai`, `pypdf`, `numpy`, `python-dotenv` |
| `.env.example` | Template for `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` |
| `.gitignore` | Keeps local secrets such as `.env` and `.streamlit/secrets.toml` out of Git |
| `.devcontainer/` | Development container configuration |
| `README.md` | Setup and deployment instructions |

## Features

### 1. Chat with a PDF

1. Upload a text-based PDF. Scanned PDFs without selectable text are rejected.
2. Click **Process PDF** to extract text page by page, split it into overlapping chunks (700 words, 100-word overlap), and index the chunks.
3. Ask questions in the chat. The app retrieves the 5 most relevant chunks and answers only from them, citing pages as `[Page N]`. If the answer is not in the excerpts, it says so.
4. Use **Overview and suggested questions** to get a quick local preview, an AI-written summary, and four suggested questions. Clicking a suggestion asks it.

### 2. Resume reviewer

1. Upload a text-based PDF or UTF-8 `.txt` resume.
2. Choose a target role: Data Analyst, Machine Learning Engineer, AI Engineer, or Data Engineer. Each role has its own list of expectations.
3. Optionally paste a job description for a more targeted review.
4. The review begins with a role-fit score out of 100. A score of **85 or higher passes**. Each review includes:
   - Overall fit
   - Strongest evidence
   - Gaps and risks
   - ATS and keyword suggestions
   - Three prioritized improvements
   - A career recommendation, whether the resume passes or fails

The prompt tells the model not to invent qualifications, metrics, or employers, and to use placeholders for missing numbers in rewritten bullets.

## AI backends

| Backend | Chat and review | PDF search | Needs |
| --- | --- | --- | --- |
| OpenAI (API) | `gpt-4o-mini` | `text-embedding-3-small` embeddings | `OPENAI_API_KEY` |
| Claude (API) | `claude-haiku-5-5` by default; editable in the sidebar | Local keyword matching (hashed word counts), no embedding service | `ANTHROPIC_API_KEY` |
| Ollama (local) | `llama3.2` by default | `nomic-embed-text` embeddings | A running Ollama server (default `http://localhost:11434`) |

With the Claude backend, PDF search is keyword-based rather than semantic, so retrieval depends on shared words between the question and the text.

## Running locally

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # then add your API key(s)
streamlit run chat.py
```

For the Ollama backend, install Ollama and pull the models first, for example `ollama pull llama3.2` and `ollama pull nomic-embed-text`.

## Deploying on Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `chat.py`.
3. Under **Settings → Secrets**, add only the keys you use:

   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   ANTHROPIC_API_KEY = "your-anthropic-api-key"
   ```

4. Save and restart the app.

Never commit real keys. The Ollama backend works in the deployed app only if its server is reachable from Streamlit's servers. `localhost` refers to the cloud host, not your computer.

## Privacy

- **OpenAI mode:** PDF excerpts and resume text are sent to OpenAI.
- **Claude mode:** PDF excerpts and resume text are sent to Anthropic's API.
- **Ollama mode:** Data stays with the Ollama server you run.

The app shows a notice about where data goes in each mode.

## Notes

- Upload only text-based PDFs. Scanned documents need OCR first.
- Uploaded files are processed in memory and are not saved to disk by the app.
- The resume score is a fit indicator for this rubric, not a prediction of hiring outcomes.
