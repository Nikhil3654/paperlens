/* Browser-side import controls. The upload token is never persisted or logged. */
(() => {
  "use strict";

  const pdfInput = document.getElementById("libraryPdf");
  const tokenInput = document.getElementById("libraryToken");
  const uploadButton = document.getElementById("libraryUploadButton");
  const status = document.getElementById("libraryUploadStatus");
  const list = document.getElementById("libraryUploadList");
  if (!pdfInput || !tokenInput || !uploadButton || !status || !list) return;

  const MAX_PDF_BYTES = 15 * 1024 * 1024;

  function setStatus(message, state = "info") {
    status.textContent = message;
    status.dataset.state = state;
  }

  async function parseApiResponse(response) {
    const type = response.headers.get("content-type") || "";
    if (!type.includes("application/json")) {
      throw new Error(`Server returned HTTP ${response.status} instead of JSON`);
    }
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`;
      throw new Error(detail);
    }
    return data;
  }

  function renderUploads(uploads) {
    list.replaceChildren();
    if (uploads.length === 0) {
      list.textContent = "No personal PDFs imported yet.";
      return;
    }
    uploads.forEach((item) => {
      const row = document.createElement("div");
      row.className = "library-upload-item";
      const title = document.createElement("strong");
      title.textContent = item.title;
      const identifier = document.createElement("span");
      identifier.textContent = item.document_id;
      row.append(title, identifier);
      list.appendChild(row);
    });
  }

  async function refreshLibrary() {
    const data = await parseApiResponse(await fetch("/api/library", { cache: "no-store" }));
    if (!Array.isArray(data.uploads)) throw new Error("Invalid library response");
    renderUploads(data.uploads.filter((item) =>
      item && typeof item.title === "string" && typeof item.document_id === "string"
    ));
  }

  async function uploadSelected() {
    if (uploadButton.disabled) return;
    const file = pdfInput.files && pdfInput.files[0];
    const token = tokenInput.value.trim();
    if (!file || !file.name.toLowerCase().endsWith(".pdf")) {
      setStatus("Choose a PDF file to import.", "error");
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      setStatus("PDF exceeds the 15 MB import limit.", "error");
      return;
    }
    if (!token) {
      setStatus("Enter the private upload token from the server terminal.", "error");
      return;
    }

    uploadButton.disabled = true;
    setStatus("Uploading and indexing… This can take some time for a new document.");
    try {
      const body = new FormData();
      body.append("file", file);
      const result = await parseApiResponse(await fetch("/api/library/upload", {
        method: "POST",
        headers: { "X-PaperLens-Upload-Token": token },
        body,
      }));
      if (!result || typeof result.title !== "string") {
        throw new Error("Upload completed without a document title");
      }
      pdfInput.value = "";
      // Refresh the library and the existing checkbox-based paper selection.
      await refreshLibrary();
      if (typeof loadPapers === "function") await loadPapers();
      if (typeof loadStatus === "function") await loadStatus();
      setStatus(`Imported: ${result.title}`, "success");
    } catch (error) {
      setStatus(`Import failed: ${error.message || "Please try again"}`, "error");
    } finally {
      uploadButton.disabled = false;
    }
  }

  uploadButton.addEventListener("click", uploadSelected);
  refreshLibrary().catch(() => setStatus("Could not load the library; check the server.", "error"));
})();
