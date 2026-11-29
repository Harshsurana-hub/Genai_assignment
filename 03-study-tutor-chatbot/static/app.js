const chatStream = document.getElementById("chatStream");
const sessionInput = document.getElementById("sessionInput");

function appendBubble(role, text, card = null, sources = []) {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  const p = document.createElement("div");
  p.textContent = text;
  div.appendChild(p);

  if (card) {
    const c = document.createElement("div");
    c.className = "study-card";
    c.innerHTML = `<h4>[${card.card_type.toUpperCase()}] ${card.title}</h4>`;
    const ul = document.createElement("ul");
    for (const item of card.items) {
      const li = document.createElement("li");
      li.textContent = item;
      ul.appendChild(li);
    }
    c.appendChild(ul);
    div.appendChild(c);
  }

  if (sources && sources.length) {
    const s = document.createElement("div");
    s.className = "sources";
    s.textContent = `Sources: ${sources.join(", ")}`;
    div.appendChild(s);
  }

  chatStream.appendChild(div);
  chatStream.scrollTop = chatStream.scrollHeight;
}

document.getElementById("askForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question) return;

  const sessionId = sessionInput.value.trim() || "study_1";
  appendBubble("user", question);
  input.value = "";

  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  const data = await res.json();
  appendBubble("tutor", data.answer, data.card, data.sources);
});

document.getElementById("clearBtn").addEventListener("click", async () => {
  const sessionId = sessionInput.value.trim() || "study_1";
  await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  chatStream.innerHTML = "";
});

document.getElementById("pdfUpload").addEventListener("change", async (e) => {
  if (!e.target.files.length) return;
  const form = new FormData();
  form.append("file", e.target.files[0]);
  const res = await fetch("/api/ingest", { method: "POST", body: form });
  const data = await res.json();
  appendBubble("tutor", `Indexed ${data.filename} (${data.chunks_added} study chunks).`);
});
