// ============================================================
// Research Assistant — frontend logic
// Talks to the FastAPI backend defined in main.py / api/routes_*.py
// ============================================================

const API_BASE_URL = "http://127.0.0.1:8000";

const state = {
  papers: [],       // [{ paper_id, filename, total_pages, sections_detected, chunks_created }]
  activeTask: "ask",
};

// ------------------------------------------------------------
// DOM references
// ------------------------------------------------------------

const el = {
  headerStatus: document.getElementById("header-status"),
  fileInput: document.getElementById("file-input"),
  uploadStatus: document.getElementById("upload-status"),
  uploadStatusText: document.getElementById("upload-status-text"),
  libraryList: document.getElementById("library-list"),
  tabs: document.querySelectorAll(".tab"),
  taskViews: document.querySelectorAll(".task-view"),
  askQuestion: document.getElementById("ask-question"),
  summarizePaper: document.getElementById("summarize-paper"),
  compareA: document.getElementById("compare-a"),
  compareB: document.getElementById("compare-b"),
  runButton: document.getElementById("run-button"),
  taskStatus: document.getElementById("task-status"),
  taskStatusText: document.getElementById("task-status-text"),
  resultSection: document.getElementById("result-section"),
  resultTitle: document.getElementById("result-title"),
  resultText: document.getElementById("result-text"),
  exportButton: document.getElementById("export-button"),
};

// ------------------------------------------------------------
// Cycling status messages
// Gives a sense of real progress instead of a generic spinner,
// so the person can tell the system is actively working.
// ------------------------------------------------------------

let statusInterval = null;

function startStatusCycle(target, messages, intervalMs = 1400) {
  let index = 0;
  target.textContent = messages[0];
  clearInterval(statusInterval);
  statusInterval = setInterval(() => {
    index = (index + 1) % messages.length;
    target.textContent = messages[index];
  }, intervalMs);
}

function stopStatusCycle() {
  clearInterval(statusInterval);
  statusInterval = null;
}

// ------------------------------------------------------------
// Typewriter effect for the result text
// The backend returns the full answer in one response (no
// streaming), so this reveals it word-by-word on the frontend
// to give a "being generated" feel instead of a hard pop-in.
// ------------------------------------------------------------

let typewriterInterval = null;

function typewriterEffect(target, fullText, speed = 18) {
  clearInterval(typewriterInterval);

  const words = fullText.split(" ");
  let index = 0;
  target.textContent = "";

  typewriterInterval = setInterval(() => {
    index++;
    target.textContent = words.slice(0, index).join(" ");
    if (index >= words.length) {
      clearInterval(typewriterInterval);
      typewriterInterval = null;
    }
  }, speed);
}

const UPLOAD_STAGES = [
  "Reading pages…",
  "Detecting sections…",
  "Splitting into chunks…",
  "Embedding and indexing…",
];

const TASK_STAGES = {
  ask: ["Locating relevant passages…", "Reading context…", "Drafting the answer…"],
  summarize: ["Reading the paper…", "Identifying key sections…", "Writing the summary…"],
  compare: ["Reading both papers…", "Aligning sections…", "Drafting the comparison…"],
  gaps: ["Reading the papers…", "Looking for open questions…", "Listing research gaps…"],
  methodology: ["Reading the methodology…", "Reconstructing the procedure…", "Writing the explanation…"],
  limitations: ["Reading the papers…", "Identifying limitations…", "Writing the list…"],
  future_work: ["Reading conclusions…", "Connecting gaps to next steps…", "Drafting suggestions…"],
  literature_review: ["Reading the papers…", "Finding points of agreement…", "Writing the review…"],
};

// ------------------------------------------------------------
// Library rendering
// ------------------------------------------------------------

function catalogNumber(paperId) {
  const suffix = paperId.slice(-6).toUpperCase();
  return `PPR-${suffix}`;
}

function renderLibrary() {
  if (state.papers.length === 0) {
    el.libraryList.innerHTML = `<p class="library-empty">No papers yet. Add a PDF to begin.</p>`;
  } else {
    el.libraryList.innerHTML = state.papers.map((paper) => `
      <div class="paper-card" data-paper-id="${paper.paper_id}">
        <div class="paper-card-top">
          <input type="checkbox" class="paper-checkbox" value="${paper.paper_id}">
          <div class="paper-card-body">
            <div class="paper-catalog-no">${catalogNumber(paper.paper_id)}</div>
            <div class="paper-title">${escapeHtml(paper.filename)}</div>
            <div class="paper-meta">${paper.total_pages} pages · ${paper.chunks_created} chunks</div>
            <div class="paper-sections">
              ${paper.sections_detected.map((s) => `<span class="section-tag">${escapeHtml(s.replace(/_/g, " "))}</span>`).join("")}
            </div>
            <button class="paper-remove" data-remove="${paper.paper_id}">Remove</button>
          </div>
        </div>
      </div>
    `).join("");
  }

  populatePaperSelects();
  el.headerStatus.textContent = state.papers.length
    ? `${state.papers.length} paper${state.papers.length === 1 ? "" : "s"} in library`
    : "";
}

function populatePaperSelects() {
  const options = state.papers
    .map((p) => `<option value="${p.paper_id}">${escapeHtml(p.filename)}</option>`)
    .join("");

  el.summarizePaper.innerHTML = `<option value="">Select a paper…</option>${options}`;
  el.compareA.innerHTML = `<option value="">Select a paper…</option>${options}`;
  el.compareB.innerHTML = `<option value="">Select a paper…</option>${options}`;
}

function getSelectedPaperIds() {
  return Array.from(document.querySelectorAll(".paper-checkbox:checked")).map((c) => c.value);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// ------------------------------------------------------------
// API calls
// ------------------------------------------------------------

async function loadPapers() {
  try {
    const res = await fetch(`${API_BASE_URL}/papers`);
    if (!res.ok) throw new Error("Could not load the library");
    const data = await res.json();
    // /papers returns paper_id + filename only; merge with any richer
    // data we already have in state from a recent upload response.
    state.papers = data.papers.map((p) => {
      const existing = state.papers.find((sp) => sp.paper_id === p.paper_id);
      return existing || { ...p, total_pages: 0, sections_detected: [], chunks_created: 0 };
    });
    renderLibrary();
  } catch (err) {
    el.headerStatus.textContent = "Could not reach the backend";
  }
}

async function uploadFiles(fileList) {
  if (!fileList.length) return;

  el.uploadStatus.hidden = false;
  startStatusCycle(el.uploadStatusText, UPLOAD_STAGES);

  const formData = new FormData();
  for (const file of fileList) formData.append("files", file);

  try {
    const res = await fetch(`${API_BASE_URL}/upload`, { method: "POST", body: formData });
    const data = await res.json();

    if (data.papers) {
      state.papers = [...state.papers, ...data.papers];
    }
    if (data.errors && data.errors.length) {
      el.headerStatus.textContent = data.errors.join(" · ");
    }
    renderLibrary();
  } catch (err) {
    el.headerStatus.textContent = "Upload failed. Check that the backend is running.";
  } finally {
    stopStatusCycle();
    el.uploadStatus.hidden = true;
    el.fileInput.value = "";
  }
}

async function removePaper(paperId) {
  try {
    await fetch(`${API_BASE_URL}/papers/${paperId}`, { method: "DELETE" });
    state.papers = state.papers.filter((p) => p.paper_id !== paperId);
    renderLibrary();
  } catch (err) {
    el.headerStatus.textContent = "Could not remove the paper";
  }
}

async function runTask() {
  const task = state.activeTask;
  let endpoint = "";
  let payload = {};
  let resultTitle = "Result";

  if (task === "ask") {
    const question = el.askQuestion.value.trim();
    if (!question) return showInlineError(el.askQuestion, "Enter a question first.");
    endpoint = "/ask";
    payload = { question, paper_ids: getSelectedPaperIds() || null };
    resultTitle = "Answer";
  } else if (task === "summarize") {
    const paperId = el.summarizePaper.value;
    if (!paperId) return showInlineError(el.summarizePaper, "Select a paper first.");
    endpoint = "/summarize";
    payload = { paper_id: paperId };
    resultTitle = "Summary";
  } else if (task === "compare") {
    const a = el.compareA.value;
    const b = el.compareB.value;
    if (!a || !b) return showInlineError(el.compareB, "Select two papers first.");
    if (a === b) return showInlineError(el.compareB, "Choose two different papers.");
    endpoint = "/compare";
    payload = { paper_a: a, paper_b: b };
    resultTitle = "Comparison";
  } else {
    const endpointMap = {
      gaps: "/gaps",
      methodology: "/methodology",
      limitations: "/limitations",
      future_work: "/future-work",
      literature_review: "/literature-review",
    };
    endpoint = endpointMap[task];
    payload = { paper_ids: getSelectedPaperIds() || null };
    resultTitle = document.querySelector(`.tab[data-task="${task}"]`).textContent;
  }

  el.runButton.disabled = true;
  el.taskStatus.hidden = false;
  startStatusCycle(el.taskStatusText, TASK_STAGES[task] || ["Working…"]);
  el.resultSection.hidden = true;

  try {
    const res = await fetch(`${API_BASE_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || "The request could not be completed.");
    }

    const data = await res.json();
    const output = data.answer || data.result || "";

    el.resultTitle.textContent = resultTitle;
    el.resultSection.hidden = false;
    typewriterEffect(el.resultText, output);
    el.exportButton.dataset.text = output;
    el.exportButton.dataset.title = resultTitle;
  } catch (err) {
    el.headerStatus.textContent = err.message;
  } finally {
    stopStatusCycle();
    el.taskStatus.hidden = true;
    el.runButton.disabled = false;
  }
}

async function exportResult() {
  const text = el.exportButton.dataset.text;
  const title = el.exportButton.dataset.title || "Research Assistant Export";
  if (!text) return;

  el.exportButton.disabled = true;
  el.exportButton.textContent = "Preparing PDF…";

  try {
    const res = await fetch(`${API_BASE_URL}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, title }),
    });
    if (!res.ok) throw new Error("Export failed");

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${title.replace(/\s+/g, "_")}.pdf`;
    link.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    el.headerStatus.textContent = "Could not export to PDF";
  } finally {
    el.exportButton.disabled = false;
    el.exportButton.textContent = "Export to PDF";
  }
}

function showInlineError(field, message) {
  clearInlineErrors();
  const error = document.createElement("p");
  error.className = "inline-error";
  error.textContent = message;
  field.insertAdjacentElement("afterend", error);
  field.focus();
}

function clearInlineErrors() {
  document.querySelectorAll(".inline-error").forEach((n) => n.remove());
}

// ------------------------------------------------------------
// Event wiring
// ------------------------------------------------------------

el.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));

el.libraryList.addEventListener("click", (e) => {
  const removeId = e.target.dataset.remove;
  if (removeId) removePaper(removeId);
});

el.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    el.tabs.forEach((t) => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");

    state.activeTask = tab.dataset.task;
    el.taskViews.forEach((v) => v.classList.toggle("active", v.dataset.view === state.activeTask));
    el.resultSection.hidden = true;
    clearInlineErrors();
  });
});

el.runButton.addEventListener("click", () => {
  clearInlineErrors();
  runTask();
});

el.exportButton.addEventListener("click", exportResult);

// ------------------------------------------------------------
// Init
// ------------------------------------------------------------

loadPapers();