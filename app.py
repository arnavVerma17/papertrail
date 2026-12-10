import csv
from collections import Counter
from collections.abc import Mapping
import hashlib
import io
from pathlib import Path

import streamlit as st

from research_assistant.pdfs import TextChunk, extract_document_chunks
from research_assistant.search import (
    diversify_by_source,
    embed_chunks,
    extract_grounded_answer,
    load_embedding_model,
    reciprocal_rank_fusion,
    search_chunks,
    semantic_search_chunks,
)
from research_assistant.evaluation import (
    EvaluationCase,
    group_evaluation_cases,
    parse_evaluation_cases,
    evaluate_retrieval_cases,
    serialize_evaluation_cases,
)
from research_assistant.generation import generate_grounded_answer, load_generator
from research_assistant.notebook import (
    MAX_SAVED_FINDINGS,
    create_finding,
    normalize_collection,
    parse_tags,
    render_notebook_markdown,
)
from research_assistant.references import (
    ENTRY_TYPES,
    build_bibtex_export,
    validate_reference_metadata,
)
from research_assistant.crossref import lookup_crossref_doi
from research_assistant.cloud_workspace import SupabaseWorkspaceStore
from research_assistant.workspace import (
    MAX_WORKSPACE_BYTES,
    MAX_WORKSPACE_DOCUMENTS,
    build_workspace_archive,
    load_workspace_archive,
    merge_named_documents,
    preview_workspace_archive,
)


st.set_page_config(page_title="Papertrail | Research workspace", page_icon=":material/menu_book:", layout="wide")

try:
    auth_config = st.secrets.get("auth")
    access_config = st.secrets.get("papertrail_access", {})
    workspace_storage_config = st.secrets.get("workspace_storage", {})
except Exception as error:
    st.error(f"Could not read the authentication settings: {error}")
    st.stop()

auth_required = auth_config is not None
auth_providers = (
    [
        key for key, value in auth_config.items()
        if key not in {"redirect_uri", "cookie_secret", "expose_tokens"}
        and isinstance(value, Mapping)
    ]
    if auth_required
    else []
)
allowed_emails = {
    str(email).strip().casefold()
    for email in access_config.get("allowed_emails", [])
    if isinstance(email, str) and email.strip()
} if isinstance(access_config, Mapping) else set()

if auth_required:
    if not auth_providers or not allowed_emails:
        st.error(
            "Sign-in is enabled, but no provider or allowed email address is configured. "
            "Add an OIDC provider under [auth.<provider>] and an allowed_emails list under [papertrail_access]."
        )
        st.stop()
    if not st.user.is_logged_in:
        st.title("Sign in to Papertrail")
        st.write("Use an approved account to open this research workspace.")
        for provider in auth_providers:
            label = provider.replace("_", " ").title()
            if st.button(f"Continue with {label}", type="primary", width="stretch", key=f"login_{provider}"):
                st.login(provider)
        st.stop()
    signed_in_email = str(st.user.get("email", "")).strip().casefold()
    if not signed_in_email or signed_in_email not in allowed_emails:
        st.title("This account does not have access")
        st.error("Sign in with an email listed in the Papertrail access settings.")
        if st.button("Sign out", type="primary"):
            st.logout()
        st.stop()

    previous_email = st.session_state.get("_papertrail_authenticated_email")
    if previous_email and previous_email != signed_in_email:
        for session_key in list(st.session_state.keys()):
            del st.session_state[session_key]
    st.session_state["_papertrail_authenticated_email"] = signed_in_email

cloud_workspace_store = None
cloud_workspace_owner = None
cloud_workspace_error = ""
cloud_storage_requested = isinstance(workspace_storage_config, Mapping) and bool(workspace_storage_config)
if cloud_storage_requested:
    if not auth_required:
        cloud_workspace_error = "Private cloud workspaces require OIDC sign-in and an approved email allowlist."
    else:
        project_url = str(workspace_storage_config.get("project_url", "")).strip()
        secret_key = str(workspace_storage_config.get("secret_key", "")).strip()
        bucket = str(workspace_storage_config.get("bucket", "papertrail-workspaces")).strip()
        identity_issuer = str(st.user.get("iss", "")).strip()
        identity_subject = str(st.user.get("sub", "")).strip()
        if not project_url or not secret_key or not identity_issuer or not identity_subject:
            cloud_workspace_error = "Private cloud workspace settings or the OIDC identity are incomplete."
        else:
            cloud_workspace_owner = hashlib.sha256(
                f"{identity_issuer}\x00{identity_subject}".encode("utf-8")
            ).hexdigest()
            try:
                cloud_workspace_store = SupabaseWorkspaceStore(
                    project_url,
                    secret_key,
                    bucket,
                    cloud_workspace_owner,
                )
            except ValueError as error:
                cloud_workspace_error = str(error)

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "processed_names" not in st.session_state:
    st.session_state.processed_names = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "evaluation_cases" not in st.session_state:
    st.session_state.evaluation_cases = []
if "evaluation_report" not in st.session_state:
    st.session_state.evaluation_report = None
if "answer_reviews" not in st.session_state:
    st.session_state.answer_reviews = {}
if "answer_outcomes" not in st.session_state:
    st.session_state.answer_outcomes = {}
if "generated_answers" not in st.session_state:
    st.session_state.generated_answers = {}
if "index_version" not in st.session_state:
    st.session_state.index_version = 0
if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = {
        name: [chunk for chunk in st.session_state.chunks if chunk.source == name]
        for name in st.session_state.processed_names
    }
if "document_files" not in st.session_state:
    st.session_state.document_files = {}
if "document_extraction_settings" not in st.session_state:
    st.session_state.document_extraction_settings = {}
if "source_metadata" not in st.session_state:
    st.session_state.source_metadata = {}
if "saved_findings" not in st.session_state:
    st.session_state.saved_findings = []
if "research_chat" not in st.session_state:
    st.session_state.research_chat = []
if "library_notice" not in st.session_state:
    st.session_state.library_notice = ""
if "active_search" not in st.session_state:
    st.session_state.active_search = {
        "query": "",
        "retrieval": "Hybrid",
        "answer_style": "Extractive",
        "limit": 5,
        "sources": list(st.session_state.processed_names),
    }
if "batch_evidence_rows" not in st.session_state:
    st.session_state.batch_evidence_rows = []
if "batch_evidence_signature" not in st.session_state:
    st.session_state.batch_evidence_signature = None
if "batch_evidence_answers" not in st.session_state:
    st.session_state.batch_evidence_answers = []


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource(show_spinner=False)
def get_answer_generator():
    return load_generator()


@st.cache_data(ttl=86_400, max_entries=256, show_spinner=False)
def get_crossref_reference(doi: str):
    return lookup_crossref_doi(doi)


def lookup_reference_from_crossref(source: str, form_id: str):
    """Prefill citation widgets from Crossref before the app reruns."""
    doi_key = f"reference_doi_{form_id}"
    try:
        fetched = get_crossref_reference(st.session_state.get(doi_key, ""))
        field_to_widget = {
            "citation_key": f"reference_key_{form_id}",
            "entry_type": f"reference_type_{form_id}",
            "title": f"reference_title_{form_id}",
            "authors": f"reference_authors_{form_id}",
            "year": f"reference_year_{form_id}",
            "venue": f"reference_venue_{form_id}",
            "doi": doi_key,
            "url": f"reference_url_{form_id}",
        }
        saved = st.session_state.source_metadata.get(source, {})
        for field, widget_key in field_to_widget.items():
            current_value = st.session_state.get(widget_key, saved.get(field, ""))
            st.session_state[widget_key] = fetched.get(field) or current_value
        st.session_state.reference_lookup_notice = (
            f"Loaded citation details from Crossref for {fetched.get('doi', 'this DOI')}. "
            "Review the fields and save them when they look right."
        )
    except ValueError as error:
        st.session_state.reference_lookup_notice = str(error)


def rebuild_library_index():
    """Rebuild the in-session chunk and embedding indexes after document changes."""
    st.session_state.processed_names = list(st.session_state.document_chunks)
    current_names = {name.casefold() for name in st.session_state.processed_names}
    st.session_state.source_metadata = {
        name: metadata for name, metadata in st.session_state.source_metadata.items()
        if name.casefold() in current_names
    }
    st.session_state.chunks = [
        chunk
        for document_chunks in st.session_state.document_chunks.values()
        for chunk in document_chunks
    ]
    st.session_state.pop("search_source_filter", None)
    st.session_state.pop("reference_source_selector", None)
    if "active_search" in st.session_state:
        st.session_state.active_search["sources"] = list(st.session_state.processed_names)
    st.session_state.index_version += 1
    st.session_state.evaluation_cases = []
    st.session_state.evaluation_report = None
    st.session_state.answer_reviews = {}
    st.session_state.answer_outcomes = {}
    st.session_state.generated_answers = {}
    st.session_state.research_chat = []
    st.session_state.embeddings = None
    if not st.session_state.chunks:
        return "Library is empty."
    try:
        st.session_state.embeddings = embed_chunks(st.session_state.chunks, get_embedding_model())
        return f"Indexed {len(st.session_state.chunks)} passages from {len(st.session_state.processed_names)} document(s)."
    except Exception as error:
        return f"Keyword search is ready, but semantic indexing failed: {error}"


if cloud_workspace_store is not None:
    loaded_owner = st.session_state.get("_papertrail_cloud_workspace_owner")
    if loaded_owner != cloud_workspace_owner:
        st.session_state["_papertrail_cloud_workspace_owner"] = cloud_workspace_owner
        if st.session_state.document_chunks:
            st.session_state.cloud_workspace_notice = (
                "Private cloud restore was skipped because this browser session already has documents. "
                "Save or back up the current workspace, then open a fresh session to load the cloud copy."
            )
        else:
            try:
                with st.spinner("Checking for your private cloud workspace..."):
                    cloud_archive = cloud_workspace_store.load()
                    if cloud_archive is None:
                        st.session_state.cloud_workspace_notice = (
                            "No private cloud workspace is saved yet. Index your papers and choose "
                            "Save private cloud workspace to keep them for your next session."
                        )
                    else:
                        cloud_bundle = load_workspace_archive(cloud_archive)
                        restored_document_chunks = {}
                        for name, file_bytes in cloud_bundle.document_files.items():
                            settings = cloud_bundle.extraction_settings.get(name, {})
                            extracted_chunks = extract_document_chunks(
                                file_bytes,
                                name,
                                ocr=settings.get("ocr") is True,
                                ocr_language=str(settings.get("language", "eng")),
                            )
                            if not extracted_chunks:
                                raise ValueError(f"No searchable text could be restored from {name}.")
                            restored_document_chunks[name] = extracted_chunks

                        st.session_state.document_files = cloud_bundle.document_files
                        st.session_state.document_extraction_settings = cloud_bundle.extraction_settings
                        st.session_state.document_chunks = restored_document_chunks
                        index_message = rebuild_library_index()
                        st.session_state.evaluation_cases = cloud_bundle.evaluation_cases
                        st.session_state.answer_reviews = cloud_bundle.answer_reviews
                        st.session_state.saved_findings = cloud_bundle.saved_findings
                        st.session_state.source_metadata = cloud_bundle.source_metadata
                        st.session_state.cloud_workspace_notice = (
                            f"Restored your private cloud workspace with {len(restored_document_chunks)} "
                            f"document(s). {index_message}"
                        )
            except (ValueError, OSError) as error:
                st.session_state.cloud_workspace_notice = f"Could not restore your private cloud workspace: {error}"

with st.sidebar:
    st.title("Papertrail")
    st.caption("Your source-grounded research library")
    if auth_required:
        st.caption(f"Signed in as {signed_in_email}")
        if st.button("Sign out", width="stretch"):
            st.logout()
    st.divider()
    with st.expander("Add research documents", expanded=not bool(st.session_state.processed_names)):
        uploads = st.file_uploader(
            "Choose documents",
            type=["pdf", "docx", "pptx", "txt", "md"],
            accept_multiple_files=True,
        )
        has_pdf_upload = any(Path(upload.name).suffix.casefold() == ".pdf" for upload in uploads or [])
        use_ocr = st.checkbox(
            "OCR scanned PDFs",
            value=False,
            disabled=not has_pdf_upload,
            help="For image-only PDFs. Requires Tesseract OCR and its language data.",
        )
        ocr_language = st.text_input(
            "OCR language code(s)",
            value="eng",
            disabled=not use_ocr,
            help="Use Tesseract language codes; combine languages with +, such as eng+spa.",
        )
    if st.button("Add / re-index selected documents", type="primary", width="stretch", disabled=not uploads):
        updated_documents = dict(st.session_state.document_chunks)
        updated_files = dict(st.session_state.document_files)
        updated_settings = dict(st.session_state.document_extraction_settings)
        successful = 0
        with st.spinner("Reading selected documents and rebuilding the library index..."):
            for upload in uploads or []:
                try:
                    file_bytes = upload.getvalue()
                    extracted = extract_document_chunks(
                        file_bytes,
                        upload.name,
                        ocr=use_ocr,
                        ocr_language=ocr_language.strip() or "eng",
                    )
                    if extracted:
                        updated_documents[upload.name] = extracted
                        updated_files[upload.name] = file_bytes
                        updated_settings[upload.name] = {
                            "ocr": use_ocr and Path(upload.name).suffix.casefold() == ".pdf",
                            "language": ocr_language.strip() or "eng",
                        }
                        successful += 1
                    else:
                        if Path(upload.name).suffix.casefold() == ".pdf":
                            st.warning(f"No selectable text found in {upload.name}; scanned PDFs need OCR.")
                        else:
                            st.warning(f"No searchable text found in {upload.name}.")
                except Exception as error:
                    if use_ocr and Path(upload.name).suffix.casefold() == ".pdf":
                        st.error(f"Could not read {upload.name}: {error}. Check that Tesseract OCR and the '{ocr_language}' language data are installed.")
                    else:
                        st.error(f"Could not read {upload.name}: {error}")
            st.session_state.document_chunks = updated_documents
            if successful:
                st.session_state.document_files = updated_files
                st.session_state.document_extraction_settings = updated_settings
            message = rebuild_library_index() if successful else None
        if message:
            if st.session_state.embeddings is not None:
                st.success(message)
            else:
                st.warning(message)
    st.divider()
    st.subheader("In this session")
    if st.session_state.processed_names:
        for index, name in enumerate(st.session_state.processed_names):
            document_col, action_col = st.columns([4, 1], vertical_alignment="center")
            with document_col:
                st.caption(f"✓ {name}")
            with action_col:
                if st.button(":material/delete:", key=f"remove_document_{index}", help=f"Remove {name}"):
                    with st.spinner(f"Removing {name} and rebuilding the index..."):
                        st.session_state.document_chunks.pop(name, None)
                        st.session_state.document_files.pop(name, None)
                        st.session_state.document_extraction_settings.pop(name, None)
                        st.session_state.source_metadata.pop(name, None)
                        rebuild_library_index()
                    st.session_state.library_notice = f"Removed {name} from this session's library."
                    st.rerun()
    else:
        st.caption("No documents indexed yet.")

    with st.expander("Workspace backup", expanded=False):
        st.caption("Save your source files, citation details, evaluation labels, answer reviews, and research notebook together. Restoring rebuilds the index and clears the current research chat.")
        if st.session_state.document_files:
            workspace_archive = None
            try:
                workspace_archive = build_workspace_archive(
                    st.session_state.document_files,
                    st.session_state.evaluation_cases,
                    st.session_state.answer_reviews,
                    st.session_state.document_extraction_settings,
                    st.session_state.saved_findings,
                    st.session_state.source_metadata,
                )
            except ValueError as error:
                st.warning(str(error))
            else:
                st.download_button(
                    "Download workspace backup",
                    data=workspace_archive,
                    file_name="papertrail-workspace.zip",
                    mime="application/zip",
                    width="stretch",
                )
                if cloud_workspace_store is not None:
                    if st.button("Save private cloud workspace", width="stretch"):
                        try:
                            with st.spinner("Saving your private cloud workspace..."):
                                cloud_workspace_store.save(workspace_archive)
                            st.success("Saved your private cloud workspace.")
                        except ValueError as error:
                            st.error(f"Could not save your private cloud workspace: {error}")
        elif st.session_state.document_chunks:
            st.info("The current session has indexed passages but no saved originals. Re-upload the documents to include them in a backup.")
        else:
            st.caption("Index a document first to create a workspace backup.")

        if cloud_workspace_store is not None:
            st.caption("Your private cloud workspace is partitioned by your authenticated OIDC account.")
        elif cloud_workspace_error:
            st.warning(cloud_workspace_error)
        elif not cloud_storage_requested:
            st.caption("Private cloud storage is optional and is not configured for this app.")
        cloud_workspace_notice = st.session_state.pop("cloud_workspace_notice", "")
        if cloud_workspace_notice:
            st.info(cloud_workspace_notice)

        workspace_upload = st.file_uploader(
            "Restore a workspace backup",
            type=["zip"],
            key="workspace_restore_upload",
        )
        workspace_preview = None
        preview_error = None
        if workspace_upload:
            workspace_bytes = workspace_upload.getvalue()
            workspace_fingerprint = hashlib.sha256(workspace_bytes).hexdigest()
            preview_cache = st.session_state.get("workspace_preview_cache", {})
            if preview_cache.get("fingerprint") == workspace_fingerprint:
                workspace_preview = preview_cache.get("preview")
                preview_error = preview_cache.get("error")
            else:
                try:
                    workspace_preview = preview_workspace_archive(workspace_bytes)
                except ValueError as error:
                    preview_error = str(error)
                st.session_state.workspace_preview_cache = {
                    "fingerprint": workspace_fingerprint,
                    "preview": workspace_preview,
                    "error": preview_error,
                }
            if preview_error:
                st.error(f"Backup preview failed: {preview_error}")
            elif workspace_preview:
                total_mb = workspace_preview.total_bytes / (1024 * 1024)
                st.caption(
                    f"Backup preview · {len(workspace_preview.documents)} documents · {total_mb:.2f} MB · "
                    f"{workspace_preview.evaluation_questions} evaluation questions · "
                    f"{workspace_preview.answer_reviews} answer reviews · "
                    f"{workspace_preview.saved_findings} notebook findings · "
                    f"{workspace_preview.references} references"
                )
                if workspace_preview.collections:
                    st.caption("Notebook collections · " + ", ".join(workspace_preview.collections))
                with st.expander("Show documents in this backup"):
                    for name, size in workspace_preview.documents:
                        size_label = f"{size / (1024 * 1024):.2f} MB" if size >= 1024 * 1024 else f"{size / 1024:.1f} KB"
                        st.caption(f"{name} · {size_label}")
        else:
            st.session_state.pop("workspace_preview_cache", None)
        has_current_library = bool(st.session_state.document_chunks)
        restore_mode = "Replace"
        confirm_replace = True
        if has_current_library:
            restore_mode = st.radio(
                "Restore behavior",
                ["Merge into current library", "Replace current library"],
                index=0,
                horizontal=True,
                help="Merge keeps other current documents and combines compatible labels and findings. A restored file with the same name replaces its current copy; labels tied to changed contents are cleared.",
            )
            if restore_mode == "Replace current library":
                confirm_replace = st.checkbox(
                    "I understand this replaces the current library and review data",
                    value=False,
                    key="confirm_workspace_restore",
                )
        if st.button(
            "Merge workspace" if restore_mode == "Merge into current library" else "Restore workspace",
            disabled=not workspace_upload or not confirm_replace or workspace_preview is None,
            width="stretch",
        ):
            try:
                bundle = load_workspace_archive(workspace_upload.getvalue())
                merging = has_current_library and restore_mode == "Merge into current library"
                existing_document_chunks = dict(st.session_state.document_chunks)
                existing_document_files = dict(st.session_state.document_files)
                existing_extraction_settings = dict(st.session_state.document_extraction_settings)
                existing_cases = list(st.session_state.evaluation_cases)
                existing_reviews = dict(st.session_state.answer_reviews)
                existing_findings = list(st.session_state.saved_findings)
                existing_source_metadata = dict(st.session_state.source_metadata)
                replaced_source_names = set()
                if merging:
                    for incoming_name, incoming_bytes in bundle.document_files.items():
                        current_name = next(
                            (
                                name for name in existing_document_chunks
                                if name.casefold() == incoming_name.casefold()
                            ),
                            None,
                        )
                        if current_name is not None and (
                            current_name != incoming_name
                            or existing_document_files.get(current_name) != incoming_bytes
                        ):
                            replaced_source_names.add(incoming_name.casefold())
                invalidated_queries = {
                    case.query
                    for case in existing_cases
                    if case.source and case.source.casefold() in replaced_source_names
                }
                if merging and replaced_source_names:
                    existing_cases = [
                        case for case in existing_cases
                        if not case.source or case.source.casefold() not in replaced_source_names
                    ]
                    existing_reviews = {
                        query: review for query, review in existing_reviews.items()
                        if query not in invalidated_queries
                    }
                if merging:
                    restored_files = merge_named_documents(existing_document_files, bundle.document_files)
                    restored_settings = merge_named_documents(
                        existing_extraction_settings, bundle.extraction_settings
                    )
                    restored_source_metadata = dict(existing_source_metadata)
                    for replaced_name in replaced_source_names:
                        restored_source_metadata = {
                            name: metadata for name, metadata in restored_source_metadata.items()
                            if name.casefold() != replaced_name
                        }
                    restored_source_metadata = merge_named_documents(
                        restored_source_metadata, bundle.source_metadata
                    )
                else:
                    restored_files = bundle.document_files
                    restored_settings = bundle.extraction_settings
                    restored_source_metadata = bundle.source_metadata

                if len(restored_files) > MAX_WORKSPACE_DOCUMENTS:
                    raise ValueError(
                        f"The merged library would have more than {MAX_WORKSPACE_DOCUMENTS} documents. "
                        "Remove documents or restore the backup by replacing the current library."
                    )
                if sum(len(contents) for contents in restored_files.values()) > MAX_WORKSPACE_BYTES:
                    raise ValueError(
                        "The merged documents exceed the 100 MB workspace backup limit. "
                        "Remove documents or restore the backup by replacing the current library."
                    )

                restored_chunks = {}
                for name, file_bytes in bundle.document_files.items():
                    settings = bundle.extraction_settings.get(name, {})
                    extracted = extract_document_chunks(
                        file_bytes,
                        name,
                        ocr=settings.get("ocr") is True,
                        ocr_language=str(settings.get("language", "eng")),
                    )
                    if not extracted:
                        raise ValueError(f"No searchable text could be restored from {name}.")
                    restored_chunks[name] = extracted

                if merging:
                    restored_chunks = merge_named_documents(existing_document_chunks, restored_chunks)

                st.session_state.document_files = restored_files
                st.session_state.document_extraction_settings = restored_settings
                st.session_state.source_metadata = restored_source_metadata
                st.session_state.document_chunks = restored_chunks
                index_message = rebuild_library_index()
                indexed_locations = {(chunk.source, chunk.page) for chunk in st.session_state.chunks}
                candidate_cases = [*existing_cases, *bundle.evaluation_cases] if merging else bundle.evaluation_cases
                restored_cases = []
                seen_cases = set()
                answerability_by_query = {}
                for case in candidate_cases:
                    previous_answerability = answerability_by_query.get(case.query)
                    if previous_answerability is not None and previous_answerability != case.answerable:
                        continue
                    answerability_by_query[case.query] = case.answerable
                    case_key = (case.query, case.source, case.page, case.answerable)
                    if case_key in seen_cases:
                        continue
                    if case.answerable and (case.source, case.page) not in indexed_locations:
                        continue
                    seen_cases.add(case_key)
                    restored_cases.append(case)
                st.session_state.evaluation_cases = restored_cases
                st.session_state.answer_reviews = (
                    {**existing_reviews, **bundle.answer_reviews} if merging else bundle.answer_reviews
                )
                for finding in existing_findings:
                    for key_prefix in ("notebook_notes", "notebook_tags", "notebook_collection"):
                        st.session_state.pop(f"{key_prefix}_{finding['id']}", None)
                if merging:
                    merged_findings = []
                    seen_finding_ids = set()
                    for finding in [*existing_findings, *bundle.saved_findings]:
                        if finding["id"] in seen_finding_ids:
                            continue
                        seen_finding_ids.add(finding["id"])
                        merged_findings.append(finding)
                    st.session_state.saved_findings = merged_findings[:MAX_SAVED_FINDINGS]
                    findings_dropped = max(0, len(merged_findings) - MAX_SAVED_FINDINGS)
                else:
                    st.session_state.saved_findings = bundle.saved_findings
                    findings_dropped = 0
                if st.session_state.embeddings is not None:
                    st.success(
                        f"{'Merged' if merging else 'Restored'} workspace. The library now contains "
                        f"{len(restored_chunks)} document(s) and {len(st.session_state.chunks)} passages."
                    )
                else:
                    st.warning(f"Workspace restored, but semantic indexing did not complete: {index_message}")
                if len(restored_cases) < len(candidate_cases):
                    st.warning("Some duplicate, conflicting, or out-of-date evaluation labels were skipped.")
                if invalidated_queries:
                    st.warning(
                        f"Cleared current evaluation labels and reviews for {len(invalidated_queries)} "
                        "question(s) whose source files were replaced by different contents. "
                        "Any labels and reviews from the backup were retained."
                    )
                if findings_dropped:
                    st.warning(f"{findings_dropped} extra notebook finding(s) were skipped because the limit is {MAX_SAVED_FINDINGS}.")
            except Exception as error:
                st.error(f"Could not restore this workspace: {error}")
    if st.session_state.library_notice:
        st.success(st.session_state.library_notice)
        st.session_state.library_notice = ""

st.title("Find the evidence in your papers")
st.markdown("Search by idea, method, or finding. Every result points back to its page, slide, or document passage.")
st.caption("Local retrieval · session-based documents · no API key required")

chunks = st.session_state.chunks
counts = Counter(chunk.source for chunk in chunks)
if chunks:
    m1, m2, m3 = st.columns(3)
    m1.metric("Documents", len(counts))
    m2.metric("Source locations indexed", len({(c.source, c.page) for c in chunks}))
    m3.metric("Passages ready", len(chunks))
else:
    with st.container(border=True):
        st.subheader("Start with your research library")
        st.write("Add PDFs, Word documents, PowerPoint files, or plain text in the sidebar. Papertrail links every passage back to its source location.")
        step1, step2, step3 = st.columns(3)
        step1.markdown("**1 · Add documents**\n\nChoose PDF, Word, PowerPoint, TXT, or Markdown files.")
        step2.markdown("**2 · Build the index**\n\nChoose whether scanned pages need OCR.")
        step3.markdown("**3 · Ask a question**\n\nCompare keyword and semantic evidence.")

st.subheader("Ask your library")
with st.form("paper_search_form"):
    search_input = st.text_input("Research question", placeholder="For example: What methods improved model calibration?")
    saved_sources = st.session_state.active_search.get("sources", st.session_state.processed_names)
    default_sources = [name for name in saved_sources if name in st.session_state.processed_names]
    if not default_sources:
        default_sources = list(st.session_state.processed_names)
    source_filter_input = st.multiselect(
        "Search within documents",
        options=st.session_state.processed_names,
        default=default_sources,
        key="search_source_filter",
        disabled=not chunks,
        help="Search and chat use only the selected documents. Re-indexing updates this selection to include the current library.",
    )
    retrieval_input = st.segmented_control(
        "Retrieval method",
        ["Hybrid", "Semantic", "TF-IDF", "Compare"],
        default="Hybrid",
        disabled=not chunks,
    )
    answer_styles = ["Extractive", "Abstractive"]
    if len(counts) >= 2 and st.session_state.embeddings is not None:
        answer_styles.append("Compare sources")
    answer_style_input = st.segmented_control(
        "Answer style",
        answer_styles,
        default="Extractive",
        disabled=not chunks,
    )
    if len(counts) < 2:
        st.caption("Compare sources is available after at least two documents are indexed.")
    elif st.session_state.embeddings is None:
        st.caption("Compare sources requires a working semantic index.")
    limit_input = st.slider("Passages to show", 1, 10, 5, disabled=not chunks)
    search_submitted = st.form_submit_button(
        "Search papers", type="primary", width="stretch", disabled=not source_filter_input
    )
if search_submitted:
    previous_sources = st.session_state.active_search.get("sources", st.session_state.processed_names)
    if set(previous_sources) != set(source_filter_input):
        st.session_state.research_chat = []
    st.session_state.active_search = {
        "query": search_input.strip(),
        "retrieval": retrieval_input or "Hybrid",
        "answer_style": answer_style_input or "Extractive",
        "limit": limit_input,
        "sources": list(source_filter_input),
    }

query = st.session_state.active_search["query"]
search_mode = st.session_state.active_search["retrieval"]
answer_style = st.session_state.active_search["answer_style"]
limit = st.session_state.active_search["limit"]
selected_sources = [
    name for name in st.session_state.active_search.get("sources", st.session_state.processed_names)
    if name in st.session_state.processed_names
]
if not selected_sources:
    selected_sources = list(st.session_state.processed_names)
selected_indices = [index for index, chunk in enumerate(chunks) if chunk.source in selected_sources]
search_chunks_scope = [chunks[index] for index in selected_indices]
search_embeddings_scope = (
    st.session_state.embeddings[selected_indices]
    if st.session_state.embeddings is not None
    else None
)
notebook_answer = ""
notebook_sources: list[dict[str, str]] = []

if query.strip():
    if not chunks:
        st.info("Add documents in the sidebar and index them to start searching.")
    else:
        candidate_limit = len(search_chunks_scope) if answer_style == "Compare sources" else limit
        semantic_candidates = []
        keyword_candidates = []
        hybrid_candidates = []
        if search_mode == "Hybrid":
            fusion_limit = min(len(search_chunks_scope), max(20, candidate_limit * 3))
            keyword_candidates = search_chunks(search_chunks_scope, query, fusion_limit)
            if search_embeddings_scope is not None:
                semantic_candidates = semantic_search_chunks(
                    search_chunks_scope, query, search_embeddings_scope, get_embedding_model(), fusion_limit
                )
            hybrid_candidates = reciprocal_rank_fusion(
                semantic_candidates, keyword_candidates, limit=candidate_limit
            )
            result_sets = [("Hybrid matches · semantic + TF-IDF", hybrid_candidates[:limit])]
        elif search_mode == "Semantic":
            if st.session_state.embeddings is None:
                st.warning("Semantic index is unavailable. Re-index the documents after installing the embedding dependency, or switch to TF-IDF.")
            else:
                semantic_candidates = semantic_search_chunks(
                    search_chunks_scope, query, search_embeddings_scope, get_embedding_model(), candidate_limit
                )
            result_sets = [("Semantic matches", semantic_candidates[:limit])]
        elif search_mode == "TF-IDF":
            keyword_candidates = search_chunks(search_chunks_scope, query, candidate_limit)
            result_sets = [("Keyword matches", keyword_candidates[:limit])]
        else:
            keyword_candidates = search_chunks(search_chunks_scope, query, candidate_limit)
            semantic_candidates = (
                semantic_search_chunks(
                    search_chunks_scope, query, search_embeddings_scope, get_embedding_model(), candidate_limit
                )
                if search_embeddings_scope is not None
                else []
            )
            result_sets = [
                ("Keyword matches · TF-IDF", keyword_candidates[:limit]),
                ("Semantic matches · sentence embeddings", semantic_candidates[:limit]),
            ]
        if not any(result for _, result in result_sets):
            st.info("No matching text found. Try different terms or check whether the document contains searchable text.")
        else:
            if len(selected_sources) < len(st.session_state.processed_names):
                st.caption(f"Searching {len(selected_sources)} of {len(st.session_state.processed_names)} indexed documents.")
            answer_evidence = (
                hybrid_candidates if search_mode == "Hybrid" else semantic_candidates or keyword_candidates
            )
            if answer_style == "Compare sources":
                answer_evidence = diversify_by_source(answer_evidence, max(limit, 2))
            if st.session_state.embeddings is not None and answer_evidence:
                answer_heading = "### Cross-source comparison" if answer_style == "Compare sources" else "### Evidence-based answer"
                st.markdown(answer_heading)
                source_count = len({chunk.source for chunk, _ in answer_evidence})
                if answer_style == "Compare sources" and source_count < 2:
                    st.info("I couldn’t find relevant evidence in at least two different documents. Try a broader question or add another source.")
                    review_available = False
                elif answer_style == "Compare sources":
                    st.caption(f"Evidence is balanced across {source_count} documents. Check these passages before generating a comparison.")
                    with st.expander("Source comparison evidence", expanded=True):
                        for source_number, (chunk, _) in enumerate(answer_evidence[:4], start=1):
                            st.caption(f"[{source_number}] {chunk.source} · {chunk.citation_location}")
                            st.write(chunk.text)
                    comparison_mode = True
                    answer_key = f"{query.strip()}::{search_mode}::{answer_style}::{st.session_state.index_version}"
                    if st.button("Generate source comparison", type="primary"):
                        try:
                            with st.spinner("Loading the local answer model and comparing sources..."):
                                tokenizer, generator = get_answer_generator()
                                generated_text, cited_passages = generate_grounded_answer(
                                    query,
                                    answer_evidence[:4],
                                    tokenizer,
                                    generator,
                                    comparison=True,
                                )
                            st.session_state.generated_answers[answer_key] = (generated_text, cited_passages)
                            st.session_state.answer_outcomes[query.strip()] = bool(generated_text)
                        except Exception as error:
                            st.error(f"Local source comparison failed: {error}")
                    generated = st.session_state.generated_answers.get(answer_key)
                    if generated and generated[0]:
                        generated_text, cited_passages = generated
                        notebook_answer = generated_text
                        notebook_sources = [
                            {
                                "citation_number": passage_number,
                                "filename": chunk.source,
                                "location": chunk.citation_location,
                                "excerpt": chunk.text[:2_000],
                            }
                            for passage_number in cited_passages[:10]
                            for chunk in [answer_evidence[passage_number - 1][0]]
                        ]
                        st.caption("Locally generated from balanced passages across different documents. Review each citation before relying on the comparison.")
                        st.write(generated_text)
                        for passage_number in cited_passages:
                            chunk = answer_evidence[passage_number - 1][0]
                            with st.expander(f"[{passage_number}] {chunk.source} · {chunk.citation_location}"):
                                st.write(chunk.text)
                        review_available = True
                    else:
                        st.info("Generate a comparison to see a cited draft. Papertrail will abstain if the sources do not support one.")
                        review_available = False
                elif answer_style == "Extractive":
                    answer = extract_grounded_answer(answer_evidence, query, get_embedding_model())
                    if answer:
                        notebook_answer = "\n\n".join(
                            f"{sentence} [{source_number}]"
                            for source_number, (sentence, _, _) in enumerate(answer[:10], start=1)
                        )
                        notebook_sources = [
                            {
                                "citation_number": source_number,
                                "filename": chunk.source,
                                "location": chunk.citation_location,
                                "excerpt": sentence[:2_000],
                            }
                            for source_number, (sentence, chunk, _) in enumerate(answer[:10], start=1)
                        ]
                        st.caption("Each sentence is copied from a retrieved passage and linked to its source location.")
                        for sentence, chunk, _ in answer:
                            st.markdown(f"> {sentence}  \n> — *[{chunk.source}, {chunk.citation_location}]*")
                        review_available = True
                    else:
                        st.info("I couldn’t find a passage that clearly supports an answer. Try rephrasing the question or adding more papers.")
                        review_available = False
                else:
                    answer_key = f"{query.strip()}::{search_mode}::{answer_style}::{st.session_state.index_version}"
                    if st.button("Generate grounded answer", type="primary"):
                        try:
                            with st.spinner("Loading the local answer model and drafting..."):
                                tokenizer, generator = get_answer_generator()
                                generated_text, cited_passages = generate_grounded_answer(
                                    query,
                                    answer_evidence[:4],
                                    tokenizer,
                                    generator,
                                )
                            st.session_state.generated_answers[answer_key] = (generated_text, cited_passages)
                            st.session_state.answer_outcomes[query.strip()] = bool(generated_text)
                        except Exception as error:
                            st.error(f"Local answer generation failed: {error}")
                    generated = st.session_state.generated_answers.get(answer_key)
                    if generated and generated[0]:
                        generated_text, cited_passages = generated
                        notebook_answer = generated_text
                        notebook_sources = [
                            {
                                "filename": chunk.source,
                                "location": chunk.citation_location,
                                "excerpt": chunk.text[:2_000],
                            }
                            for passage_number in cited_passages[:10]
                            for chunk in [answer_evidence[passage_number - 1][0]]
                        ]
                        st.caption("Locally generated from retrieved passages. Review the linked evidence before relying on it.")
                        st.write(generated_text)
                        for passage_number in cited_passages:
                            chunk = answer_evidence[passage_number - 1][0]
                            with st.expander(f"[{passage_number}] {chunk.source} · {chunk.citation_location}"):
                                st.write(chunk.text)
                        review_available = True
                    else:
                        st.info("Generate an answer to see a cited draft. If the passages don’t support one, Papertrail will abstain.")
                        review_available = False
                if review_available:
                    review_key = query.strip()
                    with st.form(f"answer_review_{review_key}"):
                        review_value = st.segmented_control(
                            "Does this draft stay supported by its cited passages?",
                            ["Supported", "Unsupported"],
                        )
                        review_saved = st.form_submit_button("Save review")
                    if review_saved:
                        if review_value:
                            st.session_state.answer_reviews[review_key] = review_value
                            st.success(f"Review saved: {review_value.lower()}.")
                        else:
                            st.warning("Choose whether the draft is supported before saving the review.")
                    elif review_key in st.session_state.answer_reviews:
                        st.caption(f"Your saved review for this question: {st.session_state.answer_reviews[review_key].lower()}.")
                    if len(st.session_state.saved_findings) >= MAX_SAVED_FINDINGS:
                        st.info(f"The notebook is full ({MAX_SAVED_FINDINGS} findings). Remove one before saving another.")
                    else:
                        query_key = hashlib.sha1(query.encode("utf-8")).hexdigest()[:12]
                        with st.form(f"save_finding_{st.session_state.index_version}_{query_key}", clear_on_submit=True):
                            finding_title = st.text_input("Notebook title", value=query, max_chars=500)
                            finding_collection = st.text_input(
                                "Collection", value="General", max_chars=60,
                                help="Group related findings together, for example a paper title or project name.",
                            )
                            finding_tags = st.text_input(
                                "Tags (comma-separated)", max_chars=1_000,
                                help="Use short labels such as methods, results, or limitations.",
                            )
                            finding_notes = st.text_area("Your research notes (optional)", height=90, max_chars=10_000)
                            save_finding = st.form_submit_button("Save finding to notebook")
                        if save_finding:
                            try:
                                st.session_state.saved_findings.insert(
                                    0,
                                    create_finding(
                                        finding_title,
                                        query,
                                        notebook_answer,
                                        notebook_sources,
                                        finding_notes,
                                        finding_tags,
                                        finding_collection,
                                    ),
                                )
                                st.success("Saved this finding, collection, tags, and source passages to the research notebook.")
                            except ValueError as error:
                                st.error(f"Could not save this finding: {error}")
            else:
                st.info("Answer drafting needs the semantic index. Re-index documents after the embedding model is available.")
            for heading, results in result_sets:
                if not results:
                    if heading.startswith("Semantic") and st.session_state.embeddings is None:
                        st.warning("Semantic search is unavailable until document indexing succeeds.")
                    else:
                        st.info(f"No relevant passages were found for {heading.lower()}. Try a different query or upload a source that covers it.")
                    continue
                st.markdown(f"#### {heading}")
                is_semantic = heading.startswith("Semantic")
                is_hybrid = heading.startswith("Hybrid")
                ranking_note = (
                    "Ranked by semantic similarity and query-term relevance."
                    if is_semantic
                    else "Combined by reciprocal rank fusion across semantic and TF-IDF rankings."
                    if is_hybrid
                    else "Ranked locally by TF-IDF cosine similarity."
                )
                score_label = "Relevance score" if is_semantic else "Fusion score" if is_hybrid else "Cosine similarity"
                st.caption(f"Showing {len(results)} passages. {ranking_note}")
                for chunk, score in results:
                    with st.container(border=True):
                        st.markdown(f"**{chunk.source} · {chunk.citation_location}**  \n{score_label} · {score:.3f}")
                        st.write(chunk.text)
else:
    st.info("Start by adding a few papers in the sidebar, then search for a concept, method, or finding.")

with st.expander("Batch evidence matrix", expanded=False):
    st.caption("Search up to 15 research questions at once. Papertrail returns source passages and locations; it does not invent a combined answer.")
    with st.form("batch_evidence_form"):
        batch_questions_text = st.text_area(
            "One research question per line",
            placeholder="What methods are used?\nWhat limitations are reported?\nWhat evidence supports the main result?",
            max_chars=6_000,
        )
        draft_batch_answers = st.checkbox(
            "Draft cited answers too (up to 5 questions)",
            help="Uses the local answer model once for each question. Always inspect the cited passages.",
        )
        batch_submitted = st.form_submit_button(
            "Build evidence matrix",
            type="primary",
            width="stretch",
            disabled=not search_chunks_scope,
        )
    if batch_submitted:
        batch_questions = []
        seen_batch_questions = set()
        for line in batch_questions_text.splitlines():
            question = line.strip()
            if question and question.casefold() not in seen_batch_questions:
                batch_questions.append(question)
                seen_batch_questions.add(question.casefold())
        if not batch_questions:
            st.warning("Enter at least one question, with each question on its own line.")
        elif len(batch_questions) > 15:
            st.warning("The batch limit is 15 unique questions. Remove some lines and submit again.")
        elif draft_batch_answers and len(batch_questions) > 5:
            st.warning("Cited answer drafting is limited to five questions per run. Reduce the list or turn off answer drafting.")
        else:
            batch_rows = []
            batch_answers = []
            batch_signature = (
                st.session_state.index_version,
                tuple(selected_sources),
                search_mode,
            )
            try:
                with st.spinner(f"Searching {len(batch_questions)} questions across the selected papers..."):
                    batch_answer_model = get_answer_generator() if draft_batch_answers else None
                    for batch_question in batch_questions:
                        if search_mode == "TF-IDF":
                            method_results = [("TF-IDF", search_chunks(search_chunks_scope, batch_question, 3))]
                        elif search_mode == "Semantic":
                            if search_embeddings_scope is None:
                                method_results = [("TF-IDF fallback", search_chunks(search_chunks_scope, batch_question, 3))]
                            else:
                                method_results = [(
                                    "Semantic",
                                    semantic_search_chunks(
                                        search_chunks_scope, batch_question, search_embeddings_scope,
                                        get_embedding_model(), 3,
                                    ),
                                )]
                        elif search_mode == "Compare":
                            batch_semantic = (
                                semantic_search_chunks(
                                    search_chunks_scope, batch_question, search_embeddings_scope,
                                    get_embedding_model(), 3,
                                )
                                if search_embeddings_scope is not None
                                else []
                            )
                            method_results = [
                                ("TF-IDF", search_chunks(search_chunks_scope, batch_question, 3)),
                                ("Semantic", batch_semantic),
                            ]
                        else:
                            batch_keyword = search_chunks(search_chunks_scope, batch_question, 20)
                            batch_semantic = (
                                semantic_search_chunks(
                                    search_chunks_scope, batch_question, search_embeddings_scope,
                                    get_embedding_model(), 20,
                                )
                                if search_embeddings_scope is not None
                                else []
                            )
                            method_results = [(
                                "Hybrid" if batch_semantic else "TF-IDF fallback",
                                reciprocal_rank_fusion(batch_semantic, batch_keyword, limit=3),
                            )]
                        for method, matches in method_results:
                            for rank, (matched_chunk, score) in enumerate(matches, start=1):
                                batch_rows.append({
                                    "Question": batch_question,
                                    "Method": method,
                                    "Rank": rank,
                                    "Source": matched_chunk.source,
                                    "Location": matched_chunk.citation_location,
                                    "Score": round(float(score), 4),
                                    "Evidence": matched_chunk.text[:1_600],
                                })
                        if draft_batch_answers and batch_answer_model:
                            answer_evidence = (
                                reciprocal_rank_fusion(
                                    method_results[0][1], method_results[1][1], limit=4
                                )
                                if len(method_results) > 1
                                else method_results[0][1][:4]
                            )
                            if answer_evidence:
                                tokenizer, generator = batch_answer_model
                                answer_text, cited_passages = generate_grounded_answer(
                                    batch_question,
                                    answer_evidence,
                                    tokenizer,
                                    generator,
                                )
                                answer_sources = [
                                    {
                                        "citation_number": passage_number,
                                        "filename": answer_evidence[passage_number - 1][0].source,
                                        "location": answer_evidence[passage_number - 1][0].citation_location,
                                        "excerpt": answer_evidence[passage_number - 1][0].text[:1_600],
                                    }
                                    for passage_number in cited_passages
                                    if 1 <= passage_number <= len(answer_evidence)
                                ]
                            else:
                                answer_text = "I couldn’t find relevant passages that support an answer."
                                answer_sources = []
                            batch_answers.append({
                                "Question": batch_question,
                                "Answer": answer_text or "I couldn’t draft a supported answer from the retrieved evidence.",
                                "Sources": answer_sources,
                            })
                st.session_state.batch_evidence_rows = batch_rows
                st.session_state.batch_evidence_signature = batch_signature
                st.session_state.batch_evidence_answers = batch_answers
            except Exception as error:
                st.session_state.batch_evidence_rows = []
                st.session_state.batch_evidence_signature = None
                st.session_state.batch_evidence_answers = []
                st.error(f"Could not build the evidence matrix: {error}")

    current_batch_signature = (
        st.session_state.index_version,
        tuple(selected_sources),
        search_mode,
    )
    if (
        st.session_state.batch_evidence_rows
        and st.session_state.batch_evidence_signature == current_batch_signature
    ):
        st.dataframe(st.session_state.batch_evidence_rows, hide_index=True, width="stretch")
        batch_csv = io.StringIO(newline="")
        batch_writer = csv.DictWriter(batch_csv, fieldnames=list(st.session_state.batch_evidence_rows[0]))
        batch_writer.writeheader()
        batch_writer.writerows(st.session_state.batch_evidence_rows)
        st.download_button(
            "Download evidence matrix (.csv)",
            data=batch_csv.getvalue().encode("utf-8"),
            file_name="papertrail-evidence-matrix.csv",
            mime="text/csv",
            width="stretch",
        )
        if st.session_state.batch_evidence_answers:
            st.markdown("#### Grounded answer drafts")
            answer_report_lines = ["# Papertrail batch research report", ""]
            for answer_index, batch_answer in enumerate(st.session_state.batch_evidence_answers, start=1):
                st.markdown(f"**{answer_index}. {batch_answer['Question']}**")
                st.write(batch_answer["Answer"])
                answer_report_lines.extend([
                    f"## {answer_index}. {batch_answer['Question']}",
                    "",
                    str(batch_answer["Answer"]),
                    "",
                    "### Cited passages",
                    "",
                ])
                for answer_source in batch_answer["Sources"]:
                    citation = (
                        f"[{answer_source['citation_number']}] {answer_source['filename']} · "
                        f"{answer_source['location']}"
                    )
                    with st.expander(citation):
                        st.write(answer_source["excerpt"])
                    answer_report_lines.extend([f"- **{citation}**", f"  > {answer_source['excerpt']}", ""])
                if not batch_answer["Sources"]:
                    answer_report_lines.extend(["No supporting source passages were cited.", ""])
            answer_report = "\n".join(answer_report_lines)
            st.download_button(
                "Download cited answer report (.md)",
                data=answer_report.encode("utf-8"),
                file_name="papertrail-batch-research-report.md",
                mime="text/markdown",
                width="stretch",
            )
    elif st.session_state.batch_evidence_rows:
        st.caption("The library, selected papers, or retrieval method changed. Rebuild the matrix to refresh its evidence.")

st.subheader("Research chat")
st.caption("Ask follow-up questions about the papers selected above. Replies are drafted from retrieved passages and include source locations.")
if len(selected_sources) < len(st.session_state.processed_names):
    st.caption(f"Chat is limited to {len(selected_sources)} selected document(s).")
chat_controls = st.container(horizontal=True, vertical_alignment="center")
with chat_controls:
    if st.button("Clear conversation", disabled=not st.session_state.research_chat):
        st.session_state.research_chat = []
        st.rerun()

for message_index, message in enumerate(st.session_state.research_chat):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            for source in message.get("sources", []):
                with st.expander(f"[{source['citation_number']}] {source['filename']} · {source['location']}"):
                    st.write(source["excerpt"])
            if message.get("sources") and not message.get("saved_to_notebook"):
                if len(st.session_state.saved_findings) >= MAX_SAVED_FINDINGS:
                    st.caption(f"The notebook is full ({MAX_SAVED_FINDINGS} findings); remove one to save this reply.")
                elif st.button("Save cited reply to research notebook", key=f"save_chat_reply_{message_index}"):
                    question = message.get("question", "")
                    st.session_state.saved_findings.insert(
                        0,
                        create_finding(
                            question[:500],
                            question,
                            message["content"],
                            message["sources"],
                        ),
                    )
                    message["saved_to_notebook"] = True
                    st.success("Saved this reply and its cited passages to the research notebook.")
            elif message.get("saved_to_notebook"):
                st.caption("Saved to the research notebook.")

chat_prompt = st.chat_input(
    "Ask a question or follow up about your selected papers",
    max_chars=5_000,
    disabled=not search_chunks_scope,
)
if chat_prompt:
    st.session_state.research_chat.append({"role": "user", "content": chat_prompt})
    with st.chat_message("user"):
        st.write(chat_prompt)

    previous_questions = [
        message["content"] for message in st.session_state.research_chat[:-1]
        if message["role"] == "user"
    ]
    retrieval_query = chat_prompt
    if previous_questions:
        retrieval_query = f"Previous research question: {previous_questions[-1]}\nFollow-up question: {chat_prompt}"
    try:
        with st.chat_message("assistant"):
            with st.status("Searching your papers and drafting a cited reply", expanded=False) as status:
                if search_mode == "Hybrid":
                    chat_keyword_results = search_chunks(search_chunks_scope, retrieval_query, 20)
                    chat_semantic_results = (
                        semantic_search_chunks(
                            search_chunks_scope, retrieval_query, search_embeddings_scope, get_embedding_model(), 20
                        )
                        if search_embeddings_scope is not None
                        else []
                    )
                    chat_results = reciprocal_rank_fusion(
                        chat_semantic_results, chat_keyword_results, limit=3
                    )
                elif search_embeddings_scope is not None:
                    chat_results = semantic_search_chunks(
                        search_chunks_scope, retrieval_query, search_embeddings_scope, get_embedding_model(), 3
                    )
                else:
                    chat_results = search_chunks(search_chunks_scope, retrieval_query, 3)
                chat_history = st.session_state.research_chat[:-1]
                if not chat_results:
                    reply, cited_passages = (
                        "I couldn’t find passages that clearly support an answer. Try rephrasing the question or adding a relevant source.",
                        [],
                    )
                    cited_sources = []
                else:
                    tokenizer, generator = get_answer_generator()
                    reply, cited_passages = generate_grounded_answer(
                        chat_prompt,
                        chat_results,
                        tokenizer,
                        generator,
                        conversation=chat_history,
                    )
                    if not reply:
                        reply = "I couldn’t find enough support in the retrieved passages to answer that reliably. Try a more specific question or search the matching passages above."
                    cited_sources = [
                        {
                            "citation_number": passage_number,
                            "filename": chunk.source,
                            "location": chunk.citation_location,
                            "excerpt": chunk.text[:2_000],
                        }
                        for passage_number in cited_passages
                        for chunk in [chat_results[passage_number - 1][0]]
                    ]
                status.update(label="Reply ready", state="complete")
            st.write(reply)
            for source in cited_sources:
                with st.expander(f"[{source['citation_number']}] {source['filename']} · {source['location']}"):
                    st.write(source["excerpt"])
        st.session_state.research_chat.append(
            {
                "role": "assistant",
                "content": reply,
                "question": chat_prompt,
                "sources": cited_sources,
                "saved_to_notebook": False,
            }
        )
    except Exception as error:
        error_reply = f"I couldn’t complete that answer: {error}"
        st.session_state.research_chat.append(
            {"role": "assistant", "content": error_reply, "sources": []}
        )
        with st.chat_message("assistant"):
            st.error(error_reply)

st.subheader(f"Research notebook · {len(st.session_state.saved_findings)} saved finding(s)")
st.caption("Group findings into collections, then search or filter them by collection and tags. Collections, tags, and notes are preserved in exports and workspace backups.")
if st.session_state.saved_findings:
    tag_options = sorted(
        {
            tag
            for finding in st.session_state.saved_findings
            for tag in finding.get("tags", [])
        },
        key=str.casefold,
    )
    collection_options = sorted(
        {str(finding.get("collection", "General")) for finding in st.session_state.saved_findings},
        key=str.casefold,
    )
    filter_col, collection_col, tag_col = st.columns([2, 1, 1])
    with filter_col:
        notebook_search = st.text_input("Search notebook", placeholder="Title, question, answer, note, or source")
    with collection_col:
        selected_collection = st.selectbox(
            "Collection",
            ["", *collection_options],
            format_func=lambda value: "All collections" if not value else value,
        )
    with tag_col:
        selected_tags = st.multiselect("Filter by tags", tag_options)
    normalized_tags = {tag.casefold() for tag in selected_tags}
    search_terms = notebook_search.casefold().strip()
    visible_findings = []
    for finding in st.session_state.saved_findings:
        searchable_text = " ".join([
            str(finding.get("title", "")),
            str(finding.get("query", "")),
            str(finding.get("answer", "")),
            str(finding.get("notes", "")),
            " ".join(str(source.get("filename", "")) for source in finding.get("sources", [])),
            " ".join(str(source.get("excerpt", "")) for source in finding.get("sources", [])),
            " ".join(str(tag) for tag in finding.get("tags", [])),
            str(finding.get("collection", "General")),
        ]).casefold()
        finding_tags = {str(tag).casefold() for tag in finding.get("tags", [])}
        collection_matches = (
            not selected_collection
            or finding.get("collection", "General") == selected_collection
        )
        if collection_matches and (not search_terms or search_terms in searchable_text) and normalized_tags.issubset(finding_tags):
            visible_findings.append(finding)
    st.caption(f"Showing {len(visible_findings)} of {len(st.session_state.saved_findings)} findings. Selected tag filters all apply.")
    if not visible_findings:
        st.info("No findings match these filters. Clear the search or choose different tags.")
    notebook_markdown = render_notebook_markdown(st.session_state.saved_findings)
    st.download_button(
        "Download research notebook (.md)",
        data=notebook_markdown.encode("utf-8"),
        file_name="papertrail-research-notebook.md",
        mime="text/markdown",
    )
    for finding in visible_findings:
        with st.expander(str(finding["title"]), expanded=False):
            st.markdown(f"**Question:** {finding['query']}")
            st.caption(f"Collection · {finding.get('collection', 'General')}")
            if finding.get("tags"):
                st.caption("Tags · " + " · ".join(finding["tags"]))
            st.markdown("**Saved finding**")
            st.write(finding["answer"])
            sources = finding["sources"]
            if sources:
                st.markdown("**Cited source passages**")
                for source_number, source in enumerate(sources, start=1):
                    st.caption(f"[{source['citation_number']}] {source['filename']} · {source['location']}")
                    st.write(source["excerpt"])
            note_key = f"notebook_notes_{finding['id']}"
            notes = st.text_area(
                "Your notes",
                value=str(finding["notes"]),
                key=note_key,
                height=100,
                max_chars=10_000,
            )
            tags_key = f"notebook_tags_{finding['id']}"
            tags = st.text_input(
                "Tags (comma-separated)",
                value=", ".join(finding.get("tags", [])),
                key=tags_key,
                max_chars=1_000,
            )
            collection_key = f"notebook_collection_{finding['id']}"
            collection = st.text_input(
                "Collection",
                value=str(finding.get("collection", "General")),
                key=collection_key,
                max_chars=60,
            )
            save_col, remove_col = st.columns(2)
            with save_col:
                if st.button("Save notebook details", key=f"save_note_{finding['id']}", width="stretch"):
                    try:
                        normalized_finding_tags = parse_tags(tags)
                        normalized_finding_collection = normalize_collection(collection)
                        finding["notes"] = notes
                        finding["tags"] = normalized_finding_tags
                        finding["collection"] = normalized_finding_collection
                        st.success("Notebook note, tags, and collection saved.")
                    except ValueError as error:
                        st.error(f"Could not save notebook tags: {error}")
            with remove_col:
                if st.button("Remove finding", key=f"remove_finding_{finding['id']}", width="stretch"):
                    st.session_state.saved_findings = [
                        item for item in st.session_state.saved_findings
                        if item["id"] != finding["id"]
                    ]
                    st.rerun()
else:
    st.info("Save a supported answer or cited chat reply to start your notebook.")

with st.expander("Citation manager · BibTeX export", expanded=False):
    st.caption("Add bibliographic details to indexed sources. Saved reference metadata is included in workspace backups.")
    st.caption("DOI lookup sends the DOI, not your document or its contents, to Crossref's public metadata API.")
    if not st.session_state.processed_names:
        st.info("Index a document first to add its citation details.")
    else:
        selected_reference_source = st.selectbox(
            "Source document",
            st.session_state.processed_names,
            key="reference_source_selector",
        )
        current_reference = st.session_state.source_metadata.get(selected_reference_source, {})
        reference_form_id = hashlib.sha1(
            f"{selected_reference_source}:{st.session_state.index_version}".encode("utf-8")
        ).hexdigest()[:12]
        with st.form(f"reference_form_{reference_form_id}"):
            reference_title = st.text_input(
                "Title",
                value=current_reference.get("title", ""),
                max_chars=1_000,
                key=f"reference_title_{reference_form_id}",
            )
            reference_authors = st.text_input(
                "Authors (BibTeX format, separated by ‘and’)",
                value=current_reference.get("authors", ""),
                max_chars=2_000,
                key=f"reference_authors_{reference_form_id}",
            )
            citation_type = current_reference.get("entry_type", "misc")
            reference_type = st.selectbox(
                "Reference type",
                sorted(ENTRY_TYPES),
                index=sorted(ENTRY_TYPES).index(citation_type) if citation_type in ENTRY_TYPES else sorted(ENTRY_TYPES).index("misc"),
                key=f"reference_type_{reference_form_id}",
            )
            ref_col1, ref_col2 = st.columns(2)
            with ref_col1:
                reference_year = st.text_input(
                    "Year",
                    value=current_reference.get("year", ""),
                    max_chars=10,
                    key=f"reference_year_{reference_form_id}",
                )
                reference_venue = st.text_input(
                    "Journal or conference",
                    value=current_reference.get("venue", ""),
                    max_chars=1_000,
                    key=f"reference_venue_{reference_form_id}",
                )
            with ref_col2:
                reference_doi = st.text_input(
                    "DOI",
                    value=current_reference.get("doi", ""),
                    max_chars=250,
                    key=f"reference_doi_{reference_form_id}",
                )
                reference_url = st.text_input(
                    "URL",
                    value=current_reference.get("url", ""),
                    max_chars=2_000,
                    key=f"reference_url_{reference_form_id}",
                )
            reference_key = st.text_input(
                "Citation key (optional)",
                value=current_reference.get("citation_key", ""),
                max_chars=100,
                key=f"reference_key_{reference_form_id}",
                help="Leave blank to generate a key from author, year, and title.",
            )
            lookup_col, save_col = st.columns(2)
            with lookup_col:
                st.form_submit_button(
                    "Look up DOI",
                    on_click=lookup_reference_from_crossref,
                    args=(selected_reference_source, reference_form_id),
                    width="stretch",
                )
            with save_col:
                save_reference = st.form_submit_button(
                    "Save reference details",
                    type="primary",
                    width="stretch",
                )
        lookup_notice = st.session_state.pop("reference_lookup_notice", "")
        if lookup_notice:
            if lookup_notice.startswith("Loaded citation details"):
                st.success(lookup_notice)
            else:
                st.warning(lookup_notice)
        if save_reference:
            try:
                st.session_state.source_metadata[selected_reference_source] = validate_reference_metadata({
                    "title": reference_title,
                    "authors": reference_authors,
                    "entry_type": reference_type,
                    "year": reference_year,
                    "venue": reference_venue,
                    "doi": reference_doi,
                    "url": reference_url,
                    "citation_key": reference_key,
                })
                st.success(f"Saved citation details for {selected_reference_source}.")
            except ValueError as error:
                st.error(f"Could not save reference details: {error}")

        bibtex_text, missing_reference_titles = build_bibtex_export(
            st.session_state.processed_names,
            st.session_state.source_metadata,
        )
        if bibtex_text:
            st.download_button(
                "Download BibTeX references (.bib)",
                data=bibtex_text.encode("utf-8"),
                file_name="papertrail-references.bib",
                mime="application/x-bibtex",
                width="stretch",
            )
        else:
            st.info("Add a title to at least one source to export a citation.")
        if missing_reference_titles:
            st.caption("Add titles to include these sources in the export: " + ", ".join(missing_reference_titles))

with st.expander("Evaluate retrieval"):
    st.caption("Label a relevant source location for each query. Locations are PDF pages, PowerPoint slides, or numbered document passages; labels stay in this app session.")
    if not chunks:
        st.info("Index documents first to create evaluation cases.")
    else:
        available_pages = sorted({(chunk.source, chunk.page) for chunk in chunks})
        location_labels = {
            (chunk.source, chunk.page): chunk.citation_location
            for chunk in chunks
        }
        with st.form("evaluation_case_form", clear_on_submit=True):
            eval_query = st.text_input("Test question")
            expected_page = st.selectbox(
                "Expected relevant source location",
                [None, *available_pages],
                format_func=lambda item: "No supporting source (unanswerable)" if item is None else f"{item[0]} · {location_labels[item]}",
            )
            expected_answerable = st.selectbox(
                "Should these papers support an answer?",
                [True, False],
                format_func=lambda value: "Yes, answerable" if value else "No, should abstain",
            )
            add_case = st.form_submit_button("Add evaluation case")
        if add_case and eval_query.strip():
            if expected_answerable and expected_page is None:
                st.warning("Choose the expected source location for an answerable question.")
            else:
                source, page = expected_page if expected_page is not None else (None, None)
                new_case = EvaluationCase(eval_query.strip(), source, page, expected_answerable)
                same_query = [
                    case
                    for case in st.session_state.evaluation_cases
                    if case.query == new_case.query
                ]
                if same_query and any(case.answerable != new_case.answerable for case in same_query):
                    st.warning("This query already has a different answerability label.")
                elif any(
                    (case.source, case.page, case.answerable)
                    == (new_case.source, new_case.page, new_case.answerable)
                    for case in same_query
                ):
                    st.info("That query and source location are already labeled.")
                else:
                    st.session_state.evaluation_cases.append(new_case)
                    st.session_state.evaluation_report = None
                    st.success("Evidence location added to the evaluation set.")

        st.download_button(
            "Download evaluation CSV template",
            data=serialize_evaluation_cases(st.session_state.evaluation_cases),
            file_name="papertrail-evaluation.csv",
            mime="text/csv",
            help="The legacy 'page' column stores a source location ID (PDF page, slide, or document passage).",
        )
        with st.form("evaluation_import_form"):
            uploaded_cases = st.file_uploader("Import labeled evaluation cases", type=["csv"])
            import_cases = st.form_submit_button("Add cases from CSV")
        if import_cases:
            if uploaded_cases is None:
                st.warning("Choose a CSV file first.")
            elif uploaded_cases.size > 1_000_000:
                st.error("Evaluation CSV must be smaller than 1 MB.")
            else:
                try:
                    imported_cases = parse_evaluation_cases(
                        uploaded_cases.getvalue().decode("utf-8-sig")
                    )
                    indexed_pages = {(chunk.source, chunk.page) for chunk in chunks}
                    missing_pages = sorted(
                        {
                            (case.source, case.page)
                            for case in imported_cases
                            if case.answerable and case.source and case.page is not None
                        }
                        - indexed_pages
                    )
                    if missing_pages:
                        missing_label = ", ".join(
                            f"{source} · location {page}" for source, page in missing_pages[:5]
                        )
                        extra = " and more" if len(missing_pages) > 5 else ""
                        st.error(
                            "These source locations are not in the current indexed library: "
                            f"{missing_label}{extra}. Check filenames and location IDs."
                        )
                    else:
                        known_cases = {
                            (case.query, case.source, case.page, case.answerable)
                            for case in st.session_state.evaluation_cases
                        }
                        new_cases = []
                        for case in imported_cases:
                            case_key = (case.query, case.source, case.page, case.answerable)
                            if case_key not in known_cases:
                                new_cases.append(case)
                                known_cases.add(case_key)
                        st.session_state.evaluation_cases.extend(new_cases)
                        st.session_state.evaluation_report = None
                        st.success(
                            f"Added {len(new_cases)} new case(s); "
                            f"skipped {len(imported_cases) - len(new_cases)} duplicate(s)."
                        )
                except (UnicodeDecodeError, csv.Error, ValueError) as error:
                    st.error(f"Could not import evaluation CSV: {error}")

        cases = st.session_state.evaluation_cases
        reviews = list(st.session_state.answer_reviews.values())
        if reviews:
            supported = sum(review == "Supported" for review in reviews)
            support_rate = supported / len(reviews)
            st.caption(f"Answer review: {support_rate:.0%} supported · {1 - support_rate:.0%} marked unsupported ({len(reviews)} question(s)).")
        if cases:
            case_groups = group_evaluation_cases(cases)
            answerable_queries = {
                query for query, query_cases in case_groups.items() if query_cases[0].answerable
            }
            unanswerable_queries = set(case_groups) - answerable_queries
            st.write(
                f"{len(case_groups)} labeled question(s) across "
                f"{len(cases)} evidence label(s) in this session"
            )
            for query, query_cases in case_groups.items():
                expectation = "answerable" if query_cases[0].answerable else "should abstain"
                expected_pages = (
                    ", ".join(
                        f"{case.source}, {location_labels.get((case.source, case.page)) or 'location ' + str(case.page)}"
                        for case in query_cases
                        if case.source and case.page is not None
                    )
                    if query_cases[0].answerable
                    else "no supporting source expected"
                )
                st.caption(f"“{query}” → {expected_pages} · {expectation}")
            if st.button("Clear evaluation cases"):
                st.session_state.evaluation_cases = []
                st.session_state.evaluation_report = None
                st.rerun()
            eval_k = st.slider("Evaluate top results", 1, 10, 5, key="eval_k")
            if st.button("Run retrieval evaluation", type="primary"):
                case_groups = group_evaluation_cases(cases)
                strategies = [("TF-IDF", lambda q: search_chunks(chunks, q, 10))]
                if st.session_state.embeddings is not None:
                    model = get_embedding_model()
                    strategies.append(("Semantic", lambda q: semantic_search_chunks(chunks, q, st.session_state.embeddings, model, 10)))
                    strategies.append((
                        "Hybrid",
                        lambda q: reciprocal_rank_fusion(
                            semantic_search_chunks(chunks, q, st.session_state.embeddings, model, 30),
                            search_chunks(chunks, q, 30),
                            limit=10,
                        ),
                    ))
                source_breakdown = []
                summary_rows, detail_rows, sweep_rows = evaluate_retrieval_cases(
                    cases, strategies, eval_k, source_breakdown=source_breakdown
                )
                judged_unanswerable = unanswerable_queries & set(st.session_state.answer_outcomes)
                abstention = None
                if judged_unanswerable:
                    false_answers = sum(st.session_state.answer_outcomes[query] for query in judged_unanswerable)
                    abstention = {
                        "false_answer_rate": false_answers / len(judged_unanswerable),
                        "evaluated": len(judged_unanswerable),
                    }
                st.session_state.evaluation_report = {
                    "k": eval_k,
                    "summary": summary_rows,
                    "details": detail_rows,
                    "sweep": sweep_rows,
                    "source_breakdown": source_breakdown,
                    "abstention": abstention,
                }
            report = st.session_state.evaluation_report
            if report:
                st.markdown(f"#### Retrieval summary · k={report['k']}")
                if report["summary"]:
                    st.dataframe(report["summary"], hide_index=True, width="stretch")
                    st.caption("Metrics count each unique source location once. nDCG uses binary relevance from your labeled locations.")
                    if report.get("source_breakdown"):
                        st.markdown("#### Performance by paper")
                        st.caption("Each row evaluates only the labeled questions and relevant locations for that paper, so results can be compared without passages from other papers competing for rank.")
                        st.dataframe(report["source_breakdown"], hide_index=True, width="stretch")
                        source_report_buffer = io.StringIO(newline="")
                        source_report_writer = csv.DictWriter(
                            source_report_buffer,
                            fieldnames=list(report["source_breakdown"][0]),
                        )
                        source_report_writer.writeheader()
                        source_report_writer.writerows(report["source_breakdown"])
                        st.download_button(
                            "Download per-paper scorecard (.csv)",
                            data=source_report_buffer.getvalue().encode("utf-8"),
                            file_name="papertrail-per-paper-scorecard.csv",
                            mime="text/csv",
                        )
                    st.markdown("#### Retrieval quality as result depth changes")
                    retrieval_names = list(dict.fromkeys(row["Retrieval"] for row in report["sweep"]))
                    for metric_name, chart_label in (("Hit rate", "Hit rate"), ("Recall", "Recall")):
                        sweep_chart = []
                        for depth in range(1, 11):
                            point = {"k": depth}
                            point.update({
                                row["Retrieval"]: row[metric_name]
                                for row in report["sweep"]
                                if row["k"] == depth
                            })
                            sweep_chart.append(point)
                        st.line_chart(
                            sweep_chart,
                            x="k",
                            y=retrieval_names,
                            x_label="Number of source locations in results (k)",
                            y_label=chart_label,
                            alt=f"{chart_label} across top source locations for each retrieval method",
                        )
                    st.caption("Hit rate shows the share of answerable questions with at least one labeled location in the top k. Recall shows the share of all labeled locations retrieved.")
                    sweep_buffer = io.StringIO(newline="")
                    sweep_writer = csv.DictWriter(sweep_buffer, fieldnames=list(report["sweep"][0]))
                    sweep_writer.writeheader()
                    sweep_writer.writerows(report["sweep"])
                    st.download_button(
                        "Download k-depth curve data",
                        data=sweep_buffer.getvalue().encode("utf-8"),
                        file_name="papertrail-retrieval-depth.csv",
                        mime="text/csv",
                    )
                    report_buffer = io.StringIO(newline="")
                    report_writer = csv.DictWriter(report_buffer, fieldnames=list(report["details"][0]))
                    report_writer.writeheader()
                    report_writer.writerows(report["details"])
                    st.download_button(
                        "Download per-question evaluation CSV",
                        data=report_buffer.getvalue().encode("utf-8"),
                        file_name="papertrail-evaluation-results.csv",
                        mime="text/csv",
                    )
                    st.markdown("#### Per-question results")
                    st.dataframe(report["details"], hide_index=True, width="stretch")
                    misses = [row for row in report["details"] if not row["Hit"]]
                    if misses:
                        st.warning(f"{len(misses)} retrieval result(s) missed all labeled locations. Review their questions and top results below.")
                else:
                    st.info("Add at least one answerable evaluation question to score retrieval.")
                if report["abstention"]:
                    abstention = report["abstention"]
                    st.markdown(f"**Abstention check** · Unsupported answer rate on unanswerable questions: {abstention['false_answer_rate']:.0%} ({abstention['evaluated']} evaluated)")
                elif unanswerable_queries:
                    st.info("Run the abstractive answer option on your unanswerable questions to measure whether it abstains.")
                judged_answerable = answerable_queries & set(st.session_state.answer_outcomes)
                if judged_answerable:
                    answered = sum(st.session_state.answer_outcomes[query] for query in judged_answerable)
                    st.markdown(f"**Answer coverage** · Answerable questions answered: {answered / len(judged_answerable):.0%} ({len(judged_answerable)} evaluated)")
                reviewed_queries = set(case_groups) & set(st.session_state.answer_reviews)
                if reviewed_queries:
                    supported_reviews = sum(st.session_state.answer_reviews[query] == "Supported" for query in reviewed_queries)
                    st.markdown(f"**Citation support** · {supported_reviews / len(reviewed_queries):.0%} supported ({len(reviewed_queries)} reviewed answers)")
                if st.session_state.embeddings is None:
                    st.info("Semantic evaluation is unavailable until semantic indexing succeeds.")
        else:
            st.caption("No evaluation cases yet.")

with st.expander("How this first milestone works"):
    st.write("Papertrail extracts text from PDFs, Word and PowerPoint documents, and plain text files, then creates source-linked passages. TF-IDF finds direct keyword overlap; semantic search uses a local sentence embedding model to find related meaning. Extractive answers copy cited source sentences. Optional abstractive answers use a local model on retrieved passages and request citations; review those citations against the source. The evaluator reports retrieval ranking, answer coverage, abstention on unanswerable questions, and manual citation support reviews.")
