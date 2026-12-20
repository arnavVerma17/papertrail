# Papertrail — grounded research assistant

Papertrail helps you search research documents and inspect the source behind each result. It extracts text from PDF, DOCX, PPTX, TXT, and Markdown files, then ranks passages with TF-IDF or local sentence embeddings strengthened by query-term matching. Citations point to PDF pages, PowerPoint slides, or document passages. It can also draft extractive or locally generated answers with source citations.

## Live demo

[Open Papertrail](https://papertrail-lowkey.streamlit.app/)

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run the built-in regression checks with:

```powershell
python -m unittest discover -s tests -v
```

GitHub Actions runs these checks on pushes to `main` and on pull requests.

## Run with Docker

Install Docker Desktop, then run:

```powershell
docker compose up --build -d
```

Open [http://localhost:8501](http://localhost:8501). The image includes Tesseract with English language data for optional OCR. A named volume keeps downloaded model files between Docker container rebuilds. The first semantic index or generated answer downloads its model. Uploaded documents and notebook state stay in the current Streamlit session unless private cloud storage is configured. Use **Workspace backup** to download a portable ZIP; Papertrail validates and previews documents, size, evaluation questions, reviews, citation metadata, and notebook collections before enabling restore. With an existing library, restoration can merge documents and compatible review data; a document with a matching filename is replaced by the backup copy, and labels tied to changed file contents are cleared.

The Compose port is bound to localhost. Optional OIDC sign-in can restrict access to an explicit email allowlist; see `.streamlit/secrets.toml.example`. Without an `[auth]` block, the app remains open for the public demo. To keep account-specific work across sessions, also configure a private Supabase Storage bucket as described below. To use another OCR language in Docker, add its Tesseract language package to the Dockerfile and rebuild.

### Configure optional sign-in

1. Create an OIDC client with your identity provider and add the app's absolute callback URL (`<app-url>/oauth2callback`) to its allowed redirect URLs. For local use, the callback is `http://localhost:8501/oauth2callback`.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`. Replace the OAuth client values, generate a long random `cookie_secret`, and list the email addresses allowed to use Papertrail.
3. For Streamlit Community Cloud, paste the same TOML settings into the app's **Settings → Secrets** panel. Update `redirect_uri` to the deployed app URL and register that exact URL with the identity provider.
4. Restart or redeploy. When an `[auth]` section exists, Papertrail requires sign-in and rejects accounts not in `allowed_emails`. Keep real secrets out of Git; `.streamlit/secrets.toml` is ignored by `.gitignore`.

### Enable persistent private workspaces

1. In Supabase, create a Storage bucket named `papertrail-workspaces` and keep it **private**. Set its maximum file size high enough for your workspace ZIPs, up to Papertrail's 100 MB backup limit.
2. Add a `[workspace_storage]` section to local secrets or the Streamlit Cloud **Settings → Secrets** panel with your Supabase project URL, a server-side secret key (or legacy service-role key), and the bucket name. The key never goes into Git or the browser.
3. Keep OIDC sign-in enabled and the email allowlist configured. Papertrail derives a private storage path from the authenticated provider issuer and subject; cloud restore is skipped if the current browser session already contains documents.
4. In **Workspace backup**, choose **Save private cloud workspace** after making changes. On the next clean sign-in session, Papertrail restores that account's latest saved backup automatically. This is an explicit save workflow, not continuous autosave.

The bucket must be private. Supabase server secret keys bypass Storage row-level security, so the key is used only by the Streamlit server; never expose it to browser code. Supabase's Storage access-control guide describes private buckets and server keys: [Storage access control](https://supabase.com/docs/guides/storage/security/access-control). Private uploads use the standard object API documented for [Storage uploads](https://supabase.com/docs/guides/storage/uploads/standard-uploads).

Upload PDF, DOCX, PPTX, TXT, or Markdown files from the sidebar and click **Add / re-index selected documents**. New files join the current session library; a selected file with the same name replaces its earlier version. Use **×** beside a document to remove it. Updating the library rebuilds its index and clears evaluation labels and answer reviews tied to the previous document set. Use **Search within documents** to limit search and research chat to selected papers; the default is all indexed documents. Choose **Hybrid** to combine semantic and TF-IDF rankings with reciprocal rank fusion, or use either method alone or compare both. Hybrid search still returns keyword results if the semantic model is unavailable. Semantic search uses `sentence-transformers/all-MiniLM-L6-v2`; it downloads the model the first time the index is built, then runs locally. Choose **Abstractive (local model)** and click **Generate grounded answer** to draft a cited answer with `google/flan-t5-small`; its model weights download on first use. Files are processed in memory for the current app session. For scanned PDFs, turn on **OCR scanned PDFs** before indexing; Tesseract and the selected language data must be installed locally.

With at least two documents indexed, choose **Compare sources** to balance evidence across sources and draft a cited comparison of supported agreements and differences.

Use **Research chat** below search results for follow-up questions. Each turn retrieves passages from the current library, keeps recent conversation context for references such as “what about its limitations?”, and shows the cited source passages under the reply. Chat stays in the current browser session and clears when the indexed library changes. Save a useful cited reply to the research notebook to keep its question, answer, and source excerpts in your workspace backup and Markdown export. Organize notebook findings into collections such as a paper or project, then search by text or filter by collection and tags such as `methods` and `limitations`. In **Citation manager**, enter a DOI to look up public metadata from the [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), review and save the returned fields, then export references to BibTeX. The lookup sends the DOI, not document contents, to Crossref; documents remain in Papertrail. The metadata also travels in workspace backups.

## Current features

- PDF extraction with optional OCR; DOCX, PPTX, TXT, and Markdown text extraction
- Source-aware citations for PDF pages, PowerPoint slides, and document passages
- Editable bibliographic metadata and portable BibTeX export
- DOI-based metadata lookup from Crossref, with manual correction and save
- Filter search and research chat to selected indexed documents
- Question-aware passage chunking for numbered Q&A PDFs, with overlap for longer answers
- Local TF-IDF and sentence embedding retrieval, with no API key required
- Hybrid reciprocal-rank fusion of keyword and semantic rankings, with TF-IDF fallback
- Batch evidence matrix for up to 15 research questions, with source-cited CSV export and optional grounded answer drafts for up to five questions
- Semantic ranking checks query terms and filters weak matches
- Side-by-side retrieval comparison
- Extractive answer drafts with source-location citations and an abstain option
- Optional abstractive answer drafts from retrieved passages, with passage citations
- Cross-source comparison mode that balances evidence across documents and cites supported agreements or differences
- Session-based research chat with follow-up context and expandable cited passages
- Retrieval evaluation with Hit@k, Precision@k, Recall@k, MRR, nDCG@k, per-question misses, and CSV results
- Side-by-side retrieval evaluation for TF-IDF, semantic, and hybrid ranking
- Per-paper retrieval scorecards with downloadable Hit@k, Precision@k, Recall@k, MRR, and nDCG@k
- Hit-rate and recall curves from k=1 to k=10, with downloadable curve data
- Session-based answer coverage, abstention checks, and manual citation reviews
- Downloadable and importable CSV evaluation sets with multiple relevant pages per question
- Starter retrieval benchmark with labeled answerable and unanswerable questions for two NLP papers
- Manual supported/unsupported answer reviews summarized in-session
- Native, branded light and dark themes
- Optional OIDC sign-in with an explicit email allowlist
- Optional account-scoped cloud workspace backups and automatic restore through Supabase Storage
- Batched search form and guided empty-library experience
- Add, replace, and remove documents in the current session library
- Download and restore a portable ZIP backup of documents, evaluation labels, answer reviews, and notebook findings
- Preserve bibliographic metadata in workspace backups
- Preview and validate workspace backup contents before restoring
- Organize notebook findings into collections; search and filter by text and tags, preserved in Markdown and workspace backups
- Optional OCR for scanned pages through the local Tesseract installation
- Source filename, page, slide, or passage location and relevance score on every result

## Roadmap

1. Add semantic retrieval with sentence embeddings and compare it against TF-IDF. *(Complete)*
2. Add abstractive answer generation from retrieved passages with citations and abstention. *(First local version complete; review outputs against cited sources.)*
3. Expand retrieval evaluation. *(Multi-location CSV labels, ranking metrics, k-depth hit-rate and recall curves, per-question misses, downloadable results, and per-paper scorecards are ready; grow the labeled benchmark with more papers.)*
4. Polish the portfolio demo and deployment workflow. *(Hosted deployment complete.)*
5. Add cross-source synthesis with source-balanced evidence. *(First version complete; validate with multiple papers.)*
6. Add batch literature review tools. *(Evidence matrix and cited answer drafts are ready; validate on a larger labeled paper set.)*
7. Prepare hosted multi-user use. *(OIDC allowlisting and per-account private cloud backups are implemented; configure Supabase secrets and validate account separation before wider use.)*

See [DEMO.md](DEMO.md) for a one-minute product walkthrough, architecture diagram, and presentation notes.
See [data/evaluation/README.md](data/evaluation/README.md) for the starter benchmark and source PDFs.

## Project layout

```text
app.py                    Streamlit interface
research_assistant/pdfs.py PDF extraction and chunking
research_assistant/search.py Local retrieval
research_assistant/generation.py Local answer generation
research_assistant/evaluation.py Retrieval and answer evaluation
DEMO.md                   Portfolio demo walkthrough
```
