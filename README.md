# Research & Career Studio

A Streamlit app for resume feedback and chatting with PDF documents. It supports
OpenAI and Claude API backends, plus Ollama when the Ollama server is reachable.

## Run locally

1. Install Python and Ollama if you plan to use the local Ollama backend.
2. Install the app dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add the API key(s) you plan to use.
   The `.env` file is for local use only and must not be uploaded to GitHub.
4. Start the app:

   ```powershell
   streamlit run chat.py
   ```

## Upload to GitHub

Create a GitHub repository, then upload the project files. Include `chat.py`,
`requirements.txt`, `.env.example`, and this README. Do not upload `.env` or
`.streamlit/secrets.toml`; both are ignored by Git.

## Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository and select `chat.py` as the app file.
3. In the app's **Settings → Secrets**, add the API key(s) you intend to use:

   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   ANTHROPIC_API_KEY = "your-anthropic-api-key"
   ```

   Remove the line for any provider you do not use. Save and restart the app.
   Do not put real keys in GitHub files or in `.env.example`.

The Ollama backend only works in the deployed app if its server is hosted at an
address that the Streamlit app can reach; `localhost` on Streamlit Cloud is not
your personal computer.
