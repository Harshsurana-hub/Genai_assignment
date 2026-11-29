const alphaRange = document.getElementById("alphaRange");
const alphaVal = document.getElementById("alphaVal");
alphaRange.addEventListener("input", () => {
  alphaVal.textContent = alphaRange.value;
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

async function refreshStatus() {
  const res = await fetch("/api/health");
  const data = await res.json();
  document.getElementById("healthBadge").textContent =
    `${data.documents} docs · ${data.chunks_indexed} chunks indexed`;

  const docsRes = await fetch("/api/documents");
  const docsData = await docsRes.json();
  const list = document.getElementById("docList");
  list.innerHTML = "";
  for (const doc of docsData.documents) {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.innerHTML = `
      <span title="${doc.filename}">${doc.filename.slice(0, 26)} (${doc.chunk_count}c)</span>
      <button class="doc-del" data-id="${doc.doc_id}">✕</button>
    `;
    li.querySelector(".doc-del").addEventListener("click", async () => {
      await fetch(`/api/documents/${doc.doc_id}`, { method: "DELETE" });
      refreshStatus();
    });
    list.appendChild(li);
  }
}

document.getElementById("uploadBtn").addEventListener("click", async () => {
  const input = document.getElementById("fileInput");
  const status = document.getElementById("uploadStatus");
  if (!input.files.length) {
    status.textContent = "Please choose a file first.";
    return;
  }
  const form = new FormData();
  form.append("file", input.files[0]);
  status.textContent = "Indexing...";
  const res = await fetch("/api/upload", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    status.textContent = `Error: ${data.detail}`;
    return;
  }
  status.textContent = `${data.status}: ${data.filename}`;
  refreshStatus();
});

document.getElementById("queryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = document.getElementById("queryInput").value.trim();
  if (!query) return;

  const payload = {
    query,
    mode: document.getElementById("modeSelect").value,
    alpha: parseFloat(alphaRange.value),
    top_k: parseInt(document.getElementById("topKInput").value, 10) || 5,
  };

  const res = await fetch("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  const card = document.getElementById("answerCard");
  card.classList.remove("hidden");
  const pill = document.getElementById("groundingPill");
  pill.textContent = data.grounded ? "Grounded Answer" : "Insufficient Context";
  pill.classList.toggle("warn", !data.grounded);

  document.getElementById("metaInfo").textContent =
    `${data.mode.toUpperCase()} · ${data.generator_mode} · ${data.latency_ms} ms`;
  document.getElementById("answerBody").textContent = data.answer;

  const container = document.getElementById("citationsContainer");
  container.innerHTML = "";
  for (const c of data.citations) {
    const pct = Math.min(100, Math.round(c.fused_score * 100));
    const div = document.createElement("div");
    div.className = "citation-card";
    div.innerHTML = `
      <div><strong>[Source ${c.source_number}]</strong> ${c.filename} (p.${c.page_number})</div>
      <div class="score-bar"><div class="score-fill" style="width:${pct}%"></div></div>
      <div class="muted">Fused: ${c.fused_score} · Lex: ${c.lexical_score} · Sem: ${c.semantic_score}</div>
      <p>${c.excerpt}</p>
    `;
    container.appendChild(div);
  }
});

document.getElementById("runEvalBtn").addEventListener("click", async () => {
  const res = await fetch("/api/evaluate?k=5");
  const data = await res.json();
  const grid = document.getElementById("evalResults");
  grid.innerHTML = "";
  for (const [mode, m] of Object.entries(data)) {
    const box = document.createElement("div");
    box.className = "eval-box";
    box.innerHTML = `
      <h3>${mode}</h3>
      <div>Precision@${m.k}: <strong>${m.precision_at_k}</strong></div>
      <div>Recall@${m.k}: <strong>${m.recall_at_k}</strong></div>
      <div>MRR: <strong>${m.mrr}</strong></div>
      <div>NDCG@${m.k}: <strong>${m.ndcg_at_k}</strong></div>
    `;
    grid.appendChild(box);
  }
});

refreshStatus();
