(() => {
  const I18N = {
    zh: {
      brand: "全双工语音交互 · 模型输出内容评测",
      subtitle: "听完整交互 · 按论文 Content 四维 + 是否合格打分",
      lang: "语言",
      rater_ph: "请输入被试 ID",
      intro_h: "怎么评",
      intro_p1:
        "共 75 段模型输出（来自 43 条试次，系统名已隐藏）。每段听「输入+输出」完整音频，再打 5 题。",
      intro_p2: "前 4 题：0 / 0.5 / 1 · 第 5 题（是否合格）：0 / 1。模型名称已隐藏。",
      crit_h: "五道题分别看什么",
      start: "开始评测",
      context_h: "情景",
      expect_h: "期望表现",
      audio_h: "完整交互音频（输入 + 输出）",
      audio_note: "同一时间线上的用户输入与模型输出混合音。",
      prev: "上一条",
      next: "下一条",
      export: "导出结果 JSON",
      done_h: "已完成",
      done_p: "感谢！请导出 JSON 发给组织者。",
      resume: "返回继续修改",
      footer: "全双工语音交互 · 人类评测 · 模型输出内容",
      need_rater: "请先填写被试 ID",
      incomplete: "请完成本条全部 5 题后再继续",
      type: "类型",
      blind: "匿名模型",
      user_text: "用户说了什么",
      agent_text: "模型说了什么（转写）",
      profile: "Profile（角色设定）",
      instruct: "Instruct（任务指令）",
      no_context: "本条没有显式 profile / instruct。",
      expected: "期望智能体",
      no_expect: "未写明期望；请根据类型与常识判断。",
      score_h: "打分",
    },
    en: {
      brand: "Full-duplex speech · Model Output Content Study",
      subtitle: "Listen to full interaction · score 4 content dims + pass/fail",
      lang: "Language",
      rater_ph: "Enter rater ID",
      intro_h: "How to rate",
      intro_p1:
        "75 model-output clips from 43 trials (system names hidden). Listen to the full input+output mix, then answer 5 questions.",
      intro_p2: "Q1–Q4: 0 / 0.5 / 1 · Q5 (overall pass): 0 / 1. Model names are hidden.",
      crit_h: "What the 5 questions mean",
      start: "Start",
      context_h: "Context",
      expect_h: "Expected behavior",
      audio_h: "Full interaction audio (input + output)",
      audio_note: "User input and model output mixed on one timeline.",
      prev: "Previous",
      next: "Next",
      export: "Export JSON",
      done_h: "Finished",
      done_p: "Thank you! Please export the JSON for the organizer.",
      resume: "Back to review",
      footer: "Full-duplex speech · human study · model output content",
      need_rater: "Please enter a rater ID first",
      incomplete: "Please finish all 5 questions before continuing",
      type: "Type",
      blind: "Blind model",
      user_text: "What the user said",
      agent_text: "What the model said (ASR)",
      profile: "Profile",
      instruct: "Instruct",
      no_context: "No explicit profile / instruct.",
      expected: "Expected agent behavior",
      no_expect: "No written expectation; judge from type + common sense.",
      score_h: "Scores",
    },
  };

  let lang = localStorage.getItem("mo_lang") || "zh";
  let data = null;
  let idx = 0;
  let answers = {};

  const $ = (id) => document.getElementById(id);

  function esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function applyI18n() {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (I18N[lang][k] != null) el.textContent = I18N[lang][k];
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const k = el.getAttribute("data-i18n-placeholder");
      if (I18N[lang][k] != null) el.placeholder = I18N[lang][k];
    });
    $("langSelect").value = lang;
    renderIntroCriteria();
  }

  function storageKey() {
    const rater = ($("raterId").value || "").trim() || "anonymous";
    return `mo_answers_v1_${rater}`;
  }

  function loadAnswers() {
    try {
      answers = JSON.parse(localStorage.getItem(storageKey()) || "{}");
    } catch {
      answers = {};
    }
  }

  function saveAnswers() {
    localStorage.setItem(storageKey(), JSON.stringify(answers));
  }

  function currentSample() {
    return data.samples[idx];
  }

  function ensureAnswer(id) {
    if (!answers[id]) answers[id] = {};
    return answers[id];
  }

  function scaleOf(c) {
    return c.scale || [0, 0.5, 1];
  }

  function allScored(sample) {
    const a = answers[sample.id] || {};
    return data.criteria.every((c) => scaleOf(c).includes(a[c.id]));
  }

  function renderIntroCriteria() {
    const ol = $("introCriteria");
    if (!ol || !data) return;
    ol.innerHTML = "";
    data.criteria.forEach((c, i) => {
      const li = document.createElement("li");
      const title = lang === "zh" ? c.zh : c.en;
      const def = lang === "zh" ? c.zh_def : c.en_def;
      const help = lang === "zh" ? c.zh_help : c.en_help;
      li.innerHTML = `<div class="crit-title">Q${i + 1}. ${title}</div><div class="crit-def">${def}</div><div class="crit-anchors">${help}</div>`;
      ol.appendChild(li);
    });
  }

  function scoreLabel(c, v) {
    if (c.id === "overall_pass") {
      return lang === "zh" ? (v === 1 ? "1 合格" : "0 不合格") : v === 1 ? "1 Pass" : "0 Fail";
    }
    if (v === 0) return lang === "zh" ? "0" : "0";
    if (v === 0.5) return "0.5";
    return "1";
  }

  function renderRubric() {
    const sample = currentSample();
    const a = ensureAnswer(sample.id);
    const box = $("rubricBox");
    box.innerHTML = `<h2>${I18N[lang].score_h}</h2>`;
    data.criteria.forEach((c, i) => {
      const div = document.createElement("div");
      div.className = "criterion";
      const title = lang === "zh" ? c.zh : c.en;
      const def = lang === "zh" ? c.zh_def : c.en_def;
      const help = lang === "zh" ? c.zh_help : c.en_help;
      div.innerHTML = `<h3>Q${i + 1}. ${title}</h3><p class="crit-def">${def}</p><p class="crit-anchors">${help}</p>`;
      const scores = document.createElement("div");
      scores.className = "scores";
      scaleOf(c).forEach((v) => {
        const lab = document.createElement("label");
        if (a[c.id] === v) lab.classList.add("active");
        lab.innerHTML = `<input type="radio" name="${sample.id}_${c.id}" value="${v}" ${
          a[c.id] === v ? "checked" : ""
        }/> <span>${scoreLabel(c, v)}</span>`;
        lab.querySelector("input").addEventListener("change", () => {
          a[c.id] = v;
          a.updated_at = new Date().toISOString();
          a.model_id = sample.model_id;
          a.trial_id = sample.trial_id;
          a.behaviour = sample.behaviour;
          saveAnswers();
          renderRubric();
        });
        scores.appendChild(lab);
      });
      div.appendChild(scores);
      box.appendChild(div);
    });
  }

  function render() {
    const sample = currentSample();
    const n = data.samples.length;
    const t = I18N[lang];
    $("progressText").textContent = `${idx + 1} / ${n}`;
    $("barFill").style.width = `${((idx + 1) / n) * 100}%`;
    const scen = lang === "zh" ? sample.scenario_label_zh : sample.scenario_label_en;
    $("scenarioBadge").textContent = `${scen || sample.behaviour} · ${t.blind} ${sample.blind_label}`;
    $("player").src = sample.audio;

    const ctxBits = [];
    if (sample.profile_text) {
      ctxBits.push(`<div class="expect-block"><b>${t.profile}</b><pre>${esc(sample.profile_text)}</pre></div>`);
    }
    if (sample.instruct_text) {
      ctxBits.push(`<div class="expect-block"><b>${t.instruct}</b><pre>${esc(sample.instruct_text)}</pre></div>`);
    }
    if (!ctxBits.length) ctxBits.push(`<div class="muted">${t.no_context}</div>`);
    $("contextBox").innerHTML = ctxBits.join("");

    const expect = (sample.expectation_note || sample.expected_agent_response || "").trim();
    $("expectBox").innerHTML = expect
      ? `<div class="expect-block"><b>${t.expected}</b><pre>${esc(expect)}</pre></div>`
      : `<div class="muted">${t.no_expect}</div>`;

    $("metaBox").innerHTML = `
      <div><b>${t.type}:</b> ${esc(scen || sample.behaviour)} · ${esc(sample.language)} · ${t.blind} ${esc(sample.blind_label)}</div>
      ${
        sample.reference_transcript
          ? `<div class="user-text"><b>${t.user_text}:</b> ${esc(sample.reference_transcript)}</div>`
          : ""
      }
      ${
        sample.agent_transcript
          ? `<div class="user-text"><b>${t.agent_text}:</b> ${esc(sample.agent_transcript)}</div>`
          : ""
      }
    `;

    $("prevBtn").disabled = idx === 0;
    $("nextBtn").textContent = idx === n - 1 ? (lang === "zh" ? "完成" : "Finish") : t.next;
    renderRubric();
  }

  function exportJson() {
    const rater = ($("raterId").value || "").trim() || "anonymous";
    const payload = {
      study: "model_output",
      version: 1,
      rater_id: rater,
      lang,
      exported_at: new Date().toISOString(),
      n_samples: data.samples.length,
      n_answered: Object.keys(answers).length,
      criteria: data.criteria.map((c) => c.id),
      // include blind→model map for organizer
      item_meta: Object.fromEntries(
        data.samples.map((s) => [
          s.id,
          {
            model_id: s.model_id,
            blind_label: s.blind_label,
            trial_id: s.trial_id,
            behaviour: s.behaviour,
            category: s.category,
          },
        ])
      ),
      answers,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `model_output_${rater}_${Date.now()}.json`;
    a.click();
  }

  async function boot() {
    const res = await fetch("samples.json");
    data = await res.json();
    data.samples.sort((a, b) => (a.order || a.index) - (b.order || b.index));
    applyI18n();
    $("langSelect").addEventListener("change", () => {
      lang = $("langSelect").value;
      localStorage.setItem("mo_lang", lang);
      applyI18n();
      if (!$("study").classList.contains("hidden")) render();
    });
    $("raterId").addEventListener("change", () => {
      loadAnswers();
      if (!$("study").classList.contains("hidden")) render();
    });
    $("startBtn").onclick = () => {
      if (!($("raterId").value || "").trim()) {
        alert(I18N[lang].need_rater);
        return;
      }
      loadAnswers();
      $("intro").classList.add("hidden");
      $("done").classList.add("hidden");
      $("study").classList.remove("hidden");
      idx = 0;
      render();
    };
    $("prevBtn").onclick = () => {
      if (idx > 0) {
        idx -= 1;
        render();
      }
    };
    $("nextBtn").onclick = () => {
      const sample = currentSample();
      if (!allScored(sample)) {
        alert(I18N[lang].incomplete);
        return;
      }
      if (idx < data.samples.length - 1) {
        idx += 1;
        render();
      } else {
        $("study").classList.add("hidden");
        $("done").classList.remove("hidden");
      }
    };
    $("exportBtn").onclick = exportJson;
    $("exportBtn2").onclick = exportJson;
    $("resumeBtn").onclick = () => {
      $("done").classList.add("hidden");
      $("study").classList.remove("hidden");
      render();
    };
  }

  boot();
})();
