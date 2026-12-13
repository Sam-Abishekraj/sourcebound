const form = document.querySelector("#ask-form");
const input = document.querySelector("#question");
const askButton = document.querySelector("#ask");
const status = document.querySelector("#status");
const answer = document.querySelector("#answer");
const citations = document.querySelector("#citations");
const citationList = document.querySelector("#citation-list");
const count = document.querySelector("#count");
const loadSample = document.querySelector("#load-sample");
const debug = document.querySelector("#debug");
const scores = document.querySelector("#scores");

async function refreshCount() {
  const response = await fetch("/api/health");
  const body = await response.json();
  const docs = body.documents;
  count.textContent = docs === 0
    ? "No documents indexed"
    : `${docs} document${docs === 1 ? "" : "s"}, ${body.chunks} passages`;
}

function setStatus(text, warn = false) {
  status.textContent = text;
  status.classList.toggle("warn", warn);
}

function renderAnswer(text, citationNumbers) {
  answer.replaceChildren();
  const pattern = /\[(\d+)\]/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    answer.append(text.slice(last, match.index));
    const n = Number(match[1]);
    if (citationNumbers.has(n)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "cite";
      button.textContent = `[${n}]`;
      button.addEventListener("click", () => selectCitation(n));
      answer.append(button);
    } else {
      answer.append(match[0]);
    }
    last = match.index + match[0].length;
  }
  answer.append(text.slice(last));
  answer.hidden = false;
}

function fmt(value) {
  return value === null || value === undefined ? "" : Number(value).toFixed(3);
}

async function renderScores(query) {
  const response = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: 5 }),
  });
  const body = await response.json();
  if (!response.ok) return;
  const table = document.createElement("table");
  const head = document.createElement("tr");
  for (const label of ["#", "Section", "Dense", "BM25", "RRF", "Rerank"]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    head.append(cell);
  }
  table.append(head);
  for (const hit of body.results) {
    const row = document.createElement("tr");
    const values = [
      String(hit.rank),
      hit.section,
      fmt(hit.dense_score),
      fmt(hit.bm25_score),
      fmt(hit.rrf_score),
      fmt(hit.rerank_score),
    ];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index !== 1) cell.className = "num";
      row.append(cell);
    });
    table.append(row);
  }
  scores.replaceChildren(table);
  debug.hidden = false;
}

function selectCitation(n) {
  const card = document.querySelector(`[data-n="${n}"]`);
  document.querySelectorAll(".card").forEach((node) => node.classList.remove("selected"));
  if (!card) return;
  card.classList.add("selected");
  card.scrollIntoView({ behavior: "smooth", block: "center" });
}

function renderCitations(items) {
  citationList.replaceChildren();
  if (!items.length) {
    citations.hidden = true;
    return;
  }
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.n = String(item.n);
    const meta = document.createElement("p");
    meta.className = "meta";
    meta.textContent = `[${item.n}] ${item.title} · ${item.section}`;
    const body = document.createElement("p");
    body.textContent = item.text;
    card.append(meta, body);
    citationList.append(card);
  }
  citations.hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;
  askButton.disabled = true;
  setStatus("Looking through the docs…");
  answer.hidden = true;
  citations.hidden = true;
  scores.replaceChildren();
  debug.hidden = true;
  debug.open = false;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const body = await response.json();
    if (!response.ok) {
      setStatus(body.detail || "The request failed.", true);
      return;
    }
    const numbers = new Set(body.citations.map((item) => item.n));
    renderAnswer(body.answer, numbers);
    renderCitations(body.citations);
    const dropped = (body.verification.claims || []).filter((claim) => !claim.supported).length;
    const bits = [body.refused ? "No supporting passage." : "Citations checked."];
    if (dropped) bits.push(`${dropped} unsupported sentence${dropped === 1 ? "" : "s"} removed.`);
    if (body.warning) bits.push(body.warning);
    bits.push(body.generator);
    setStatus(bits.join(" "));
    await renderScores(query);
  } catch (error) {
    setStatus("Could not reach the API.", true);
  } finally {
    askButton.disabled = false;
  }
});

loadSample.addEventListener("click", async () => {
  loadSample.disabled = true;
  setStatus("Indexing the sample handbook…");
  try {
    const response = await fetch("/api/ingest/corpus", { method: "POST" });
    const body = await response.json();
    if (!response.ok) {
      setStatus(body.detail || "Could not index the handbook.", true);
      return;
    }
    const created = body.filter((item) => item.status !== "unchanged").length;
    setStatus(created ? `Indexed ${body.length} files.` : "Handbook already indexed.");
    await refreshCount();
  } catch (error) {
    setStatus("Could not reach the API.", true);
  } finally {
    loadSample.disabled = false;
  }
});

refreshCount().catch(() => {
  count.textContent = "API unavailable";
});
