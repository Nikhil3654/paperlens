/* QASPER passage retrieval; kept separate from the PDF answer contract. */
(() => {
  "use strict";

  const collection = document.getElementById("paperlensCollection");
  const description = document.getElementById("collectionDescription");
  const workspace = document.getElementById("qasperWorkspace");
  const status = document.getElementById("qasperStatus");
  const papers = document.getElementById("qasperPaper");
  const question = document.getElementById("qasperQuestion");
  const mode = document.getElementById("qasperMode");
  const rerank = document.getElementById("qasperRerank");
  const searchButton = document.getElementById("qasperSearchButton");
  const results = document.getElementById("qasperResults");
  const feedback = document.getElementById("qasperFeedback");
  if (![collection, description, workspace, status, papers, question, mode,
        rerank, searchButton, results, feedback].every(Boolean)) return;

  let ready = false;
  let initialized = false;

  async function api(url, options) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      throw new Error(`API returned HTTP ${response.status} instead of JSON`);
    }
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`);
    }
    return data;
  }

  function showFeedback(message, state = "info") {
    feedback.textContent = message;
    feedback.dataset.state = state;
  }

  function setCollection() {
    const isQasper = collection.value === "qasper";
    document.body.classList.toggle("qasper-active", isQasper);
    workspace.hidden = !isQasper;
    description.textContent = isQasper
      ? "Search sections and paragraphs in QASPER; results are passages, not generated answers."
      : "Ask questions using the original and uploaded PDFs, with page citations.";
    if (isQasper && !initialized) {
      initialized = true;
      initialize().catch((error) => {
        ready = false;
        searchButton.disabled = true;
        status.textContent = "QASPER unavailable";
        showFeedback(error.message || "Unable to load the research collection", "error");
      });
    }
  }

  async function initialize() {
    ready = false;
    searchButton.disabled = true;
    status.textContent = "Checking local QASPER collection…";
    const state = await api("/api/qasper/status", { cache: "no-store" });
    if (!state.ready) {
      status.textContent = "QASPER pilot not imported";
      showFeedback("Run the QASPER import and build commands in PowerShell, then refresh this page.", "error");
      return;
    }
    if (!state.index_prepared) {
      status.textContent = `${state.paper_count} papers imported; index not built`;
      showFeedback("Run: python -m scripts.qasper_pilot build, then refresh this page.", "error");
      return;
    }
    const listing = await api("/api/qasper/papers", { cache: "no-store" });
    if (!Array.isArray(listing.papers)) throw new Error("Unexpected QASPER paper list");
    papers.replaceChildren();
    const all = document.createElement("option");
    all.value = "";
    all.textContent = "All QASPER papers";
    papers.appendChild(all);
    listing.papers.forEach((paper) => {
      if (!paper || typeof paper.paper_id !== "string" || typeof paper.title !== "string") return;
      const option = document.createElement("option");
      option.value = paper.paper_id;
      option.textContent = paper.title;
      papers.appendChild(option);
    });
    papers.value = "";
    ready = true;
    searchButton.disabled = false;
    status.textContent = `${state.paper_count} papers · ${state.chunk_count} chunks`;
    showFeedback("Choose a paper or search the entire pilot collection.");
  }

  function renderResults(passages) {
    results.replaceChildren();
    if (!passages.length) {
      results.textContent = "No matching passages found.";
      return;
    }
    passages.forEach((passage, index) => {
      if (!passage || typeof passage.text !== "string" || typeof passage.citation !== "string") {
        throw new Error("QASPER API returned malformed evidence");
      }
      const card = document.createElement("article");
      card.className = "qasper-evidence-card";
      const heading = document.createElement("strong");
      heading.textContent = `${index + 1}. ${passage.paper_title}`;
      const cite = document.createElement("p");
      cite.className = "qasper-citation";
      cite.textContent = passage.citation;
      const text = document.createElement("p");
      text.textContent = passage.text;
      card.append(heading, cite, text);
      results.appendChild(card);
    });
  }

  async function search() {
    if (!ready || searchButton.disabled) return;
    const text = question.value.trim();
    if (!text || text.length > 500) {
      showFeedback("Enter a research question of 1–500 characters.", "error");
      return;
    }
    searchButton.disabled = true;
    searchButton.textContent = "Finding passages…";
    results.replaceChildren();
    showFeedback("Retrieving evidence from QASPER…");
    try {
      const data = await api("/api/qasper/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          search_mode: mode.value,
          paper_id: papers.value || null,
          top_k: 5,
          rerank: rerank.checked,
        }),
      });
      if (data.task !== "passage_retrieval" || !Array.isArray(data.results)) {
        throw new Error("Unexpected QASPER search response");
      }
      renderResults(data.results);
      showFeedback(`Found ${data.results.length} passage(s). These are source excerpts, not verified answers.`, "success");
    } catch (error) {
      results.replaceChildren();
      showFeedback(`Search failed: ${error.message || "Please try again"}`, "error");
    } finally {
      searchButton.disabled = false;
      searchButton.textContent = "Find passages";
    }
  }

  collection.addEventListener("change", setCollection);
  searchButton.addEventListener("click", search);
  question.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") search();
  });
  setCollection();
})();
