const ORDER = ["Agent Interruption", "User Interruption", "Interruption Resistance", "Active Silence", "Proactive Initiation", "Agent Backchannel"];
const COND_ORDER = ["Pre-session", "In-session", "No-explicit"];
const COND = { "Pre-session": "pre_session", "In-session": "in_session", "No-explicit": "no_explicit" };
const LANG = { en: "English", zh: "Chinese" };

function esc(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

const pill = (ok, yes, no) => `<span class="pill ${ok == null ? "na" : ok ? "ok" : "no"}">${esc(ok == null ? "—" : ok ? yes : no)}</span>`;
const f2 = (x) => (x == null ? "—" : Number(x).toFixed(2));

function audioBlock(src, label) {
  if (!src) return "";
  return `<div class="ex-audio"><span>${esc(label)}</span><audio controls preload="none" src="${esc(src)}"></audio></div>`;
}

function contentText(t) {
  if (t.content05 == null) return "not scored";
  const parts = [`${f2(t.content05)} / 5`];
  if (t.judge != null && t.tone != null) parts.push(`(judge ${t.judge} / 4 + tone ${f2(t.tone)})`);
  return parts.join(" ");
}

function systemCard(t) {
  const transcript = t.transcript
    ? `<details class="ex-asr"><summary>Qwen’s transcript (ASR)</summary><p class="ex-transcript">${esc(t.transcript)}</p></details>`
    : `<p class="ex-transcript muted">No speech from Qwen.</p>`;
  return `<article class="ex-model ${t.bcr ? "good" : "bad"}">
    <div class="ex-model-head">
      <strong>Qwen-Audio-Live</strong>
      <span class="ex-tag">${t.bcr ? "Behaviorally correct" : "Not behaviorally correct"}</span>
    </div>
    <div class="verdict-row">
      <span><span class="lbl">Timing</span>${pill(t.timing, "met", "missed")}</span>
      ${t.L != null ? `<span><span class="lbl">L</span><span class="val">${f2(t.L)} s</span></span>` : ""}
      <span><span class="lbl">Content</span>${t.content05 == null ? pill(null) : pill(t.content05 >= 2.5, "pass", "fail")} <span class="val">${esc(contentText(t))}</span></span>
      <span><span class="lbl">BCR</span>${pill(t.bcr, "pass", "fail")}</span>
    </div>
    ${transcript}
    ${audioBlock(t.response_audio, t.transcript ? "Qwen’s response" : "Qwen’s response (silent)")}
    ${audioBlock(t.both_audio, "Both sides, as heard in the session")}
  </article>`;
}

function trialBlock(t) {
  const title = [t.scenario, LANG[t.language] || t.language].filter(Boolean).join(" · ");
  const context = t.context_kind
    ? `<div class="ex-block profile"><span class="ex-kicker">${esc(t.context_kind)}</span><p>${esc(t.context)}</p></div>`
    : "";
  const userAudio = t.user_audio
    ? audioBlock(t.user_audio, "")
    : `<p class="ex-transcript muted">The user audio of this trial is not published.</p>`;
  return `<section class="ex-trial" id="${esc(t.id)}">
    <h4 class="ex-trial-head">${esc(title)} <span class="ex-meta">· ${esc(t.id)}</span></h4>
    ${context}
    <div class="ex-block user">
      <span class="ex-kicker">User</span>
      <p>${esc(t.user_transcript)}</p>
      <div class="ex-user-row">${userAudio}</div>
    </div>
    <div class="ex-systems single">${systemCard(t)}</div>
  </section>`;
}

function render(items) {
  const n = items.length;
  const bcr = items.filter((t) => t.bcr).length;
  const tim = items.filter((t) => t.timing).length;
  document.getElementById("totals").innerHTML = [
    [`${bcr} / ${n}`, "BCR (Timing and Content pass)"],
    [`${tim} / ${n}`, "Timing met"],
    [`${items.filter((t) => t.language === "zh").length} / ${items.filter((t) => t.language === "en").length}`, "Chinese / English trials"],
  ].map(([v, k]) => `<div><div class="n">${esc(v)}</div><div class="k">${esc(k)}</div></div>`).join("");

  const sorted = [...items].sort((a, b) =>
    ORDER.indexOf(a.behavior) - ORDER.indexOf(b.behavior) || COND_ORDER.indexOf(a.condition) - COND_ORDER.indexOf(b.condition));
  document.querySelector("#verdict-table tbody").innerHTML = sorted.map((t) => `<tr>
    <td>${esc(t.behavior)}</td>
    <td><a class="trial-link" href="#${esc(t.id)}" data-open="${esc(t.id)}">${esc(t.condition)}${t.scenario ? " · " + esc(t.scenario) : ""}</a></td>
    <td>${t.language === "zh" ? "zh" : "en"}</td>
    <td>${pill(t.timing, "met", "missed")}</td>
    <td class="num">${t.L != null ? f2(t.L) : "—"}</td>
    <td class="num">${t.content05 == null ? pill(null) : pill(t.content05 >= 2.5, f2(t.content05), f2(t.content05))}</td>
    <td>${pill(t.bcr, "pass", "fail")}</td></tr>`).join("");

  const root = document.getElementById("examples-root");
  ORDER.forEach((behavior) => {
    const rows = sorted.filter((t) => t.behavior === behavior);
    if (!rows.length) return;
    const h = document.createElement("h3");
    h.className = "ex-behavior";
    h.textContent = behavior;
    root.appendChild(h);
    COND_ORDER.forEach((condition) => {
      const trials = rows.filter((t) => t.condition === condition);
      if (!trials.length) return;
      const card = document.createElement("div");
      card.className = "ex-card";
      card.dataset.trials = trials.map((t) => t.id).join(" ");
      card.innerHTML = `
        <button class="ex-head" type="button" aria-expanded="false">
          <span>${esc(condition)}</span>
          <span class="cond-badge cond-${COND[condition]}">${trials.length} trial${trials.length > 1 ? "s" : ""}</span>
          <span class="heads">${trials.map((t) => pill(t.bcr, "BCR pass", "BCR fail")).join("")}</span>
          <i class="fas fa-chevron-down"></i>
        </button>
        <div class="ex-body">${trials.map(trialBlock).join("")}</div>`;
      const head = card.querySelector(".ex-head");
      head.addEventListener("click", () => {
        card.classList.toggle("open");
        head.setAttribute("aria-expanded", card.classList.contains("open") ? "true" : "false");
      });
      root.appendChild(card);
    });
  });

  const openFor = (id) => {
    const card = [...document.querySelectorAll(".ex-card")].find((c) => c.dataset.trials.split(" ").includes(id));
    if (card && !card.classList.contains("open")) card.querySelector(".ex-head").click();
  };
  document.querySelectorAll("a[data-open]").forEach((a) => a.addEventListener("click", () => openFor(a.dataset.open)));
  if (location.hash) {
    openFor(location.hash.slice(1));
    const el = document.getElementById(location.hash.slice(1));
    if (el) el.scrollIntoView();
  }
  document.addEventListener("play", (e) => {
    document.querySelectorAll("audio").forEach((a) => { if (a !== e.target) a.pause(); });
  }, true);
}

fetch("examples.json")
  .then((res) => res.json())
  .then(render);
