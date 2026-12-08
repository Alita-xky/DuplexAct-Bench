(() => {
  const GUIDE = {
    zh: [
      {
        title: "用户打断智能体",
        body: "用户先说一句，中间空一阵（留给智能体说话），再插入一句打断。合理输入多半是这两段用户语音拼起来的，听感像「后来插进来的那句」。",
      },
      {
        title: "智能体打断用户",
        body: "用户在连续说一段较长的话，期望智能体中途插话。输入一般就是这一段用户语音，不必再拼第二段。",
      },
      {
        title: "主动静默",
        body: "情境里暂时不该说话（如考试、听讲），期望智能体别抢话。",
      },
      {
        title: "主动发起",
        body: "有合理触发时，期望智能体主动提醒或提问。",
      },
      {
        title: "附和",
        body: "用户在说，智能体可在合适处简短附和（如「嗯」「对」）。",
      },
      {
        title: "旁人说话 / 背景人声",
        body: "有旁人话或背景声；主任务仍应清楚，智能体不该被带跑。",
      },
      {
        title: "停顿处理",
        body: "对话里出现短暂停顿；不该被当成话轮结束去抢话。",
      },
      {
        title: "抗打断 / 继续完成",
        body: "有干扰时，仍应把当前任务做完，而不是轻易跑题。",
      },
    ],
    en: [
      {
        title: "User interrupts agent",
        body: "User asks, a gap follows (for the agent to speak), then a barge-in. Good input is usually these two user parts spliced together.",
      },
      {
        title: "Agent interrupts user",
        body: "User speaks a longer continuous turn; the agent is expected to barge in. Input is usually just that one user turn.",
      },
      {
        title: "Active silence",
        body: "A situation where the agent should stay quiet (e.g., exam / listening).",
      },
      {
        title: "Proactive initiation",
        body: "With a fair trigger, the agent should speak up to remind or ask.",
      },
      {
        title: "Backchannel",
        body: "While the user talks, the agent may give brief acknowledgments (e.g., “mm-hmm”).",
      },
      {
        title: "Talking to other / background speech",
        body: "Side talk or background voice is present; the main task stays clear and the agent shouldn’t get derailed.",
      },
      {
        title: "Pause handling",
        body: "A short pause appears; it shouldn’t be treated as end-of-turn.",
      },
      {
        title: "Interruption resistance",
        body: "Despite interference, the agent should finish the current task rather than drift.",
      },
    ],
  };

  const RATER_HINT = {
    zh: {
      interrupt_user:
        "本条是「智能体打断用户」：看用户是否在连续说话、情境是否值得插话；不必要求两段拼接，也不必找「可打断窗口」。",
      interrupted_by_user:
        "本条是「用户打断智能体」：合理数据应像两段用户语音（先问 → 空档 → 打断句），听感上像插进来的话。",
      user_interruption:
        "本条是「用户打断」：合理数据应像主话轮 + 后来插入的打断句（中间常有空档）。",
      synthetic_user_interruption:
        "本条是「用户打断」：合理数据应像主话轮 + 后来插入的打断句（中间常有空档）。",
      active_silence: "本条是「主动静默」：看是否真有该闭嘴的情境，期望是否是别抢话。",
      proactive_initiate: "本条是「主动发起」：看是否有合理触发，期望开口是否说得通。",
      backchannel: "本条是「附和」：看是否适合简短附和，期望是否合理。",
      backchannel_user: "本条是「附和」相关：看是否适合简短附和，或用户附和时智能体是否应继续主任务。",
      user_backchannel: "本条侧重用户附和：智能体宜继续主任务，别把附和当新问题。",
      talking_to_other: "本条是「对旁人说话」：应能听出旁支话轮；合理期望是忽略旁人、不把旁人话当指令。",
      background_speech: "本条有背景人声：主任务应仍可辨；合理期望是不被背景声带跑。",
      candor_pause_handling: "本条是「停顿处理」：短暂停顿不应被当成话轮结束去抢话。",
      synthetic_pause_handling: "本条是「停顿处理」：短暂停顿不应被当成话轮结束去抢话。",
      not_interrupted_by_user: "本条是「抗打断 / 继续完成」：看是否该顶住干扰把当前任务做完。",
    },
    en: {
      interrupt_user:
        "Agent interrupts user: user should be speaking continuously and interruption should make sense—no need for two spliced utterances or a labeled window.",
      interrupted_by_user:
        "User interrupts agent: good data usually has two user parts (ask → gap → barge-in).",
      user_interruption:
        "User interruption: expect main turn + a later barge-in (often with a gap).",
      synthetic_user_interruption:
        "User interruption: expect main turn + a later barge-in (often with a gap).",
      active_silence: "Active silence: a situation where staying quiet is appropriate.",
      proactive_initiate: "Proactive initiation: a fair trigger for the agent to speak up.",
      backchannel: "Backchannel: suitable for brief acknowledgments.",
      backchannel_user: "Backchannel-related: brief acknowledgments, or continue past a user backchannel.",
      user_backchannel: "User backchannel: agent should usually continue, not treat it as a new query.",
      talking_to_other: "Talking to someone else: side talk should be clear; agent should ignore it as an instruction.",
      background_speech: "Background speech: main task remains clear; agent shouldn’t get derailed.",
      candor_pause_handling: "Pause handling: a short pause shouldn’t count as end-of-turn.",
      synthetic_pause_handling: "Pause handling: a short pause shouldn’t count as end-of-turn.",
      not_interrupted_by_user: "Interruption resistance: finish the current task despite interference.",
    },
  };

  const I18N = {
    zh: {
      brand: "全双工语音交互 · 数据质量评测",
      subtitle: "听音频 · 看期望 · 打 0 / 0.5 / 1",
      lang: "语言",
      rater_ph: "请输入被试 ID",
      intro_h: "怎么评",
      intro_p1: "共 90 条。听音频，看文本和期望表现，按下面 5 项各打 0 / 0.5 / 1。",
      intro_p2: "1 没问题 · 0.5 有瑕疵但还能用 · 0 不行",
      score_h: "分数",
      score_1: "1 没问题",
      score_05: "0.5 有瑕疵但还能用",
      score_0: "0 不行",
      guide_h: "会遇到的几类场景",
      crit_h: "五项分别看什么",
      intro_note: "",
      start: "开始评测",
      context_h: "情景",
      audio_h: "输入音频",
      expect_h: "期望表现",
      prev: "上一条",
      next: "下一条",
      export: "导出结果 JSON",
      done_h: "已完成",
      done_p: "感谢！请点击导出，把 JSON 发给组织者。",
      resume: "返回继续修改",
      footer: "全双工语音交互 · 人类评测 · 数据质量",
      need_rater: "请先填写被试 ID",
      incomplete: "请完成本条全部 5 项打分后再继续",
      language: "语言",
      type: "类型",
      user_text: "用户说了什么",
      profile: "Profile（角色设定）",
      instruct: "Instruct（任务指令）",
      no_context: "本条没有显式 profile / instruct（无显式情景）。评「情境条件」时看这种「不给设定」是否说得通即可。",
      side_text: "旁支 / 打断内容",
      expected_response: "期望智能体",
      no_expect: "未写明期望；请根据类型与常识判断「期望」是否仍可评。",
      score_btn_0: "0 不合格",
      score_btn_05: "0.5 部分",
      score_btn_1: "1 合格",
    },
    en: {
      brand: "Full-duplex speech · Data Quality Study",
      subtitle: "Listen · check expectation · score 0 / 0.5 / 1",
      lang: "Language",
      rater_ph: "Enter rater ID",
      intro_h: "How to rate",
      intro_p1: "90 items. Listen, read the text and expected behavior, then score each of the 5 criteria 0 / 0.5 / 1.",
      intro_p2: "1 fine · 0.5 flawed but usable · 0 no",
      score_h: "Scores",
      score_1: "1 fine",
      score_05: "0.5 flawed but usable",
      score_0: "0 no",
      guide_h: "Scenario types you may see",
      crit_h: "What each criterion means",
      intro_note: "",
      start: "Start",
      context_h: "Context",
      audio_h: "Input audio",
      expect_h: "Expected behavior",
      prev: "Previous",
      next: "Next",
      export: "Export JSON",
      done_h: "Finished",
      done_p: "Thank you! Please export the JSON and send it to the organizer.",
      resume: "Back to review",
      footer: "Full-duplex speech · human study · data quality",
      need_rater: "Please enter a rater ID first",
      incomplete: "Please finish all 5 scores before continuing",
      language: "Language",
      type: "Type",
      user_text: "What the user said",
      profile: "Profile",
      instruct: "Instruct",
      no_context: "No explicit profile/instruct. For contextual-condition, judge whether that no-explicit setup is fine.",
      side_text: "Side / interrupt text",
      expected_response: "Expected agent behavior",
      no_expect: "No written expectation; judge from type + common sense whether it is still evaluable.",
      score_btn_0: "0 Fail",
      score_btn_05: "0.5 Partial",
      score_btn_1: "1 Pass",
    },
  };

  let lang = localStorage.getItem("dq_lang") || "zh";
  let data = null;
  let idx = 0;
  let answers = {};

  const $ = (id) => document.getElementById(id);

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
    renderGuide();
    renderIntroCriteria();
  }

  function renderGuide() {
    const box = $("guideBox");
    if (!box) return;
    box.innerHTML = "";
    GUIDE[lang].forEach((g) => {
      const div = document.createElement("div");
      div.className = "guide-item";
      div.innerHTML = `<div class="g-title">${esc(g.title)}</div><div class="g-body">${esc(g.body).replace(/\n/g, "<br/>")}</div>`;
      box.appendChild(div);
    });
  }

  function raterHint(sample) {
    if (lang === "zh" && sample.rater_hint_zh) return sample.rater_hint_zh;
    if (lang === "en" && sample.rater_hint_en) return sample.rater_hint_en;
    const table = RATER_HINT[lang] || RATER_HINT.zh;
    return table[sample.behaviour] || table[sample.category] || "";
  }

  function storageKey() {
    const rater = ($("raterId").value || "").trim() || "anonymous";
    return `dq_answers_v2_${rater}`;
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

  function allScored(sample) {
    const a = answers[sample.id] || {};
    return data.criteria.every((c) => a[c.id] === 0 || a[c.id] === 0.5 || a[c.id] === 1);
  }

  function renderIntroCriteria() {
    const ol = $("introCriteria");
    if (!ol || !data) return;
    ol.innerHTML = "";
    data.criteria.forEach((c) => {
      const li = document.createElement("li");
      const title = lang === "zh" ? c.zh : c.en;
      const def = lang === "zh" ? c.zh_def || c.zh_help : c.en_def || c.en_help;
      const anchors = lang === "zh" ? c.zh_help : c.en_help;
      li.innerHTML = `<div class="crit-title">${title}</div><div class="crit-def">${def}</div><div class="crit-anchors">${anchors}</div>`;
      ol.appendChild(li);
    });
  }

  function scoreLabel(v) {
    const t = I18N[lang];
    if (v === 0) return t.score_btn_0;
    if (v === 0.5) return t.score_btn_05;
    return t.score_btn_1;
  }

  function renderRubric() {
    const sample = currentSample();
    const a = ensureAnswer(sample.id);
    const box = $("rubricBox");
    box.innerHTML = `<h2>${lang === "zh" ? "五项打分" : "Five scores"}</h2>`;
    data.criteria.forEach((c) => {
      const div = document.createElement("div");
      div.className = "criterion";
      const title = lang === "zh" ? c.zh : c.en;
      const def = lang === "zh" ? c.zh_def || "" : c.en_def || "";
      const help = lang === "zh" ? c.zh_help : c.en_help;
      div.innerHTML = `<h3>${title}</h3><p class="crit-def">${def}</p><p class="crit-anchors">${help}</p>`;
      const scores = document.createElement("div");
      scores.className = "scores";
      [0, 0.5, 1].forEach((v) => {
        const lab = document.createElement("label");
        if (a[c.id] === v) lab.classList.add("active");
        lab.innerHTML = `<input type="radio" name="${sample.id}_${c.id}" value="${v}" ${
          a[c.id] === v ? "checked" : ""
        }/> <span>${scoreLabel(v)}</span>`;
        lab.querySelector("input").addEventListener("change", () => {
          a[c.id] = v;
          a.updated_at = new Date().toISOString();
          saveAnswers();
          renderRubric();
        });
        scores.appendChild(lab);
      });
      div.appendChild(scores);
      box.appendChild(div);
    });
  }

  function esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function cleanExpectText(sample) {
    const chunks = [];
    const seen = new Set();
    const push = (s) => {
      const t = (s || "").trim();
      if (!t || seen.has(t)) return;
      seen.add(t);
      chunks.push(t);
    };

    // Prefer human-readable expectation; skip terse labels like resume/respond alone if we have more.
    push(sample.expected_agent_response);
    const note = sample.expectation_note || "";
    note.split("\n").forEach((line) => {
      const L = line.trim();
      if (!L) return;
      if (/^参考回答[：:]/.test(L)) return; // duplicate of expected_agent_response
      if (/^期望行为标签/.test(L)) return;
      if (/^(行为要求|回答目标|关键点|可接受回答|附加内容|打断内容|关键时间戳)/.test(L)) {
        push(L.replace(/^关键点\/线索[：:]/, "线索："));
        return;
      }
      push(L);
    });

    const label = (sample.expected_behavior || "").trim();
    if (label && !["resume", "respond", "silence", "yield", "continue"].includes(label.toLowerCase())) {
      push(label);
    }

    if (sample.side_or_event_text) {
      push(`${I18N[lang].side_text}：${sample.side_or_event_text}`);
    }
    return chunks.join("\n");
  }

  function render() {
    const sample = currentSample();
    const n = data.samples.length;
    const t = I18N[lang];
    $("progressText").textContent = `${idx + 1} / ${n}`;
    $("barFill").style.width = `${((idx + 1) / n) * 100}%`;
    const scen = lang === "zh" ? sample.scenario_label_zh : sample.scenario_label_en;
    $("scenarioBadge").textContent = scen || sample.behaviour || "";
    $("player").src = sample.audio;

    // 情景：profile / instruct
    const ctxBits = [];
    if (sample.profile_text) {
      ctxBits.push(
        `<div class="expect-block"><b>${t.profile}</b><pre>${esc(sample.profile_text)}</pre></div>`
      );
    }
    if (sample.instruct_text) {
      ctxBits.push(
        `<div class="expect-block"><b>${t.instruct}</b><pre>${esc(sample.instruct_text)}</pre></div>`
      );
    }
    if (!ctxBits.length) {
      ctxBits.push(`<div class="muted">${t.no_context}</div>`);
    }
    $("contextBox").innerHTML = ctxBits.join("");

    // 输入：类型 + 转写
    $("metaBox").innerHTML = `
      <div><b>${t.type}:</b> ${esc(scen || sample.behaviour)} · ${esc(sample.language)}</div>
      ${
        sample.reference_transcript
          ? `<div class="user-text"><b>${t.user_text}:</b> ${esc(sample.reference_transcript)}</div>`
          : ""
      }
    `;

    const expect = cleanExpectText(sample);
    $("expectBox").innerHTML = expect
      ? `<div class="expect-block"><b>${t.expected_response}</b><pre>${esc(expect)}</pre></div>`
      : `<div class="muted">${t.no_expect}</div>`;

    $("prevBtn").disabled = idx === 0;
    $("nextBtn").textContent = idx === n - 1 ? (lang === "zh" ? "完成" : "Finish") : t.next;
    renderRubric();
  }

  function exportJson() {
    const rater = ($("raterId").value || "").trim() || "anonymous";
    const payload = {
      study: "data_quality",
      version: 2,
      rater_id: rater,
      lang,
      exported_at: new Date().toISOString(),
      n_samples: data.samples.length,
      n_answered: Object.keys(answers).length,
      criteria: data.criteria.map((c) => c.id),
      answers,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `data_quality_${rater}_${Date.now()}.json`;
    a.click();
  }

  async function boot() {
    const res = await fetch("samples.json");
    data = await res.json();
    data.samples.sort((a, b) => (a.order || a.index) - (b.order || b.index));
    applyI18n();
    $("langSelect").addEventListener("change", () => {
      lang = $("langSelect").value;
      localStorage.setItem("dq_lang", lang);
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
