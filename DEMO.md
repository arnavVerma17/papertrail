# Papertrail demo guide

## Live demo

[Open Papertrail](https://papertrail-lowkey.streamlit.app/)

## One-minute overview

Papertrail is a source-first research workspace for searching PDFs, Word and PowerPoint files, and plain text documents. It combines keyword retrieval with local sentence embeddings, keeps source-location citations, and lets readers compare evidence before reviewing an optional answer draft.

## Demo flow

1. Add two or three research documents in the sidebar and build the library index.
2. Select which indexed papers to search, enter a concept question using wording that differs from the papers, choose a retrieval method, and click **Search papers**. Start with **Hybrid** to combine semantic and keyword rankings, then compare **Semantic**, **TF-IDF**, and **Compare**. The retrieval evaluator includes hybrid ranking alongside the individual methods. With at least two documents indexed, choose **Compare sources** to build a cited synthesis from balanced passages across documents.
3. Open a result and verify its source location. Choose an extractive answer first, then try **Abstractive** and inspect every cited passage.
4. Mark the answer **Supported** or **Unsupported**. In **Evaluate retrieval**, add labeled questions or import a CSV set, then compare Hit@k, Precision@k, Recall@k, MRR, and nDCG@k. Inspect the per-paper scorecard and hit-rate and recall curves from k=1 to k=10, review per-question misses, and download the scorecard, result, and curve CSVs.
5. Use **Workspace backup** to download a portable ZIP. Select a backup to preview its contents, then restore it into an empty session, merge it with the current library, or replace the current library after confirmation.
6. For an image-only scan, re-index it with **OCR scanned PDFs** enabled.
7. Save a useful answer to the **Research notebook**, assign a collection and tags, search or filter saved findings, add notes, and export the notebook as Markdown.
8. Continue the inquiry in **Research chat**: ask a follow-up such as “What limitations do the authors mention?”, expand the citations to check the evidence, and save a useful reply to the research notebook.
9. Open **Batch evidence matrix**, enter up to 15 research questions on separate lines, and export ranked passages with source locations as CSV. Optionally draft cited answers for up to five questions and download the Markdown report; inspect its source excerpts.
10. Open **Citation manager**, enter a paper DOI and look up its metadata from Crossref. Review and save the fields, export the references as BibTeX, then download a workspace backup to verify the metadata is preserved.

## What to emphasize

- Retrieval is local after the models have downloaded; there is no API key requirement.
- Every passage stays attached to its source file and page, slide, or document passage.
- The answer generator receives retrieved passages and is instructed to cite them; readers should still check those citations against the paper.
- Without private cloud storage, documents and evaluation labels live in the Streamlit session. The Docker volume stores model files, not uploaded PDFs.
- With Supabase Storage configured, each approved OIDC account can save a private workspace archive and have it restored on its next clean session. Saving is manual. Workspace ZIP backups preserve original documents, extraction settings, evaluation labels, answer reviews, citation metadata, and notebook findings; the semantic index is rebuilt on restore.
- Merge mode keeps other current documents and combines compatible labels, reviews, and findings; same-name files use the restored copy, and labels tied to changed file contents are cleared.
- Saved findings keep the question, cited passages, and your notes together; export them as Markdown for reports or study notes.
- Notebook tags and text search help organize findings; both tags and notes travel with workspace backups and Markdown exports.
- Collections group findings by paper, project, or topic, and appear in the app, Markdown export, and workspace backup.
- Research chat uses recent turns to resolve follow-ups, but each factual reply is grounded in newly retrieved passages; conversation history stays in the current session.
- Export labeled questions as CSV to keep a reusable evaluation set; imported filenames and location IDs must match the currently indexed documents.

## Evaluation CSV

After indexing the documents you want to evaluate, choose **Download evaluation CSV template** in **Evaluate retrieval**. Add one test question per row using these columns:

| Column | Meaning |
|---|---|
| `query` | The question or information need to search for |
| `source` | Exact uploaded filename containing relevant evidence; leave blank if unanswerable |
| `page` | One-based source location ID (PDF page, slide, or document passage); leave blank if unanswerable |
| `answerable` | `true` if the indexed papers support an answer, otherwise `false` |

If one question has relevant evidence at more than one source location, repeat its `query` on a separate row for each location. Papertrail groups those rows into one evaluation question and counts a hit when any labeled location is retrieved. For an unanswerable question, set `answerable` to `false` and leave `source` and `page` blank. Import the CSV into a session with the matching documents indexed. Papertrail checks that each answerable label points to an indexed source location, adds new cases, and skips duplicates. Keep the CSV file to reuse the labels in later sessions.

For a ready-made comparison, use the [two-paper Transformer starter set](data/evaluation/README.md). Download the linked arXiv PDFs, rename them to the filenames listed there, upload both into Papertrail, and import `data/evaluation/transformer_starter.csv`.

## Architecture

```mermaid
flowchart LR
    DOC[PDF / DOCX / PPTX / TXT / MD] --> EX[Format-specific text extraction]
    EX --> CH[Source-aware passages]
    CH --> KW[TF-IDF retrieval]
    CH --> EMB[Local sentence embeddings]
    KW --> F[RRF hybrid fusion]
    EMB --> F
    F --> R[Ranked evidence]
    R --> BM[Batch evidence matrix and CSV]
    R --> AN[Extractive or local generated draft]
    AN --> CIT[Source-location citations and manual review]
```

| Layer | Implementation |
|---|---|
| Document extraction | PyMuPDF for PDFs, python-docx, python-pptx, and text readers; source-aware overlapping passages |
| Keyword retrieval | scikit-learn TF-IDF and cosine similarity |
| Semantic retrieval | `sentence-transformers/all-MiniLM-L6-v2` embeddings |
| Answer drafts | Extractive sentence selection or local `google/flan-t5-small` generation |
| Evaluation | Manually labeled source locations, Hit@k, Precision@k, Recall@k, MRR, nDCG@k, answerability, citation reviews |
| Interface and runtime | Streamlit, dual light/dark theme, Docker Compose |

## Run the demo

See [README.md](README.md) for local Python, Docker, optional OIDC sign-in, and persistent cloud workspace setup. The Docker setup binds the app to localhost at [http://localhost:8501](http://localhost:8501). Without OIDC secrets, the app remains open; use the email allowlist and a private Supabase Storage bucket for account-separated workspaces.
