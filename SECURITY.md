# Security notes

FinGuard AI is a local demo. It is not built to be put on a public server.

- **Local only.** The server listens on `127.0.0.1` and refuses requests whose Host header is not `localhost:8000`.
  It only accepts POST requests from its own page (custom header plus Origin check), so other websites open in
  your browser cannot use it.
- **API key.** Set `NVIDIA_API_KEY` in your terminal. Never put it in a file. Run `python check_secrets.py`
  before every push. If a key was ever committed, change it: deleting the file does not remove it from history.
- **Privacy.** The question, the answer and passages of the filing are sent to NVIDIA's API. Do not use
  confidential documents. Uploaded files are saved in `data/uploads/` (listed in `.gitignore`).
- **Prompt injection.** Text inside a filing or an answer can try to steer the AI's verdicts. Use the evidence
  shown next to each verdict to confirm important results.
- **Limits.** Uploads: `.htm`, `.html`, `.txt`, `.pdf`, up to 60 MB. Answers up to 20,000 characters.
- **Reporting.** Open a GitHub issue, without posting any keys or private documents.
