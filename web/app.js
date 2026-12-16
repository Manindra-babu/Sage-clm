(() => {
  const TOOL_EXAMPLES = (window.SAGE_EXPORT && window.SAGE_EXPORT.tool_cases) || [];

  const EXTRA_EXAMPLES = [
    {
      domain: "Incident Response",
      query: "The checkout API is returning 502 errors after the latest deploy. What should I do first?",
      candidates: [
        "rollback_deployment: Roll back the service to the previous stable release",
        "send_marketing_email: Send a promotional newsletter to subscribers",
        "create_figma_design: Generate a new UI mockup in Figma",
        "restart_laptop: Reboot the developer workstation",
      ],
    },
    {
      domain: "Customer Support",
      query: "A customer says they were charged twice for their monthly subscription and wants a refund.",
      candidates: [
        "issue_duplicate_refund: Verify duplicate charge in billing and refund the extra payment",
        "delete_customer_account: Permanently delete the customer account",
        "upgrade_plan: Upgrade the customer to the enterprise tier",
        "reset_wifi_router: Ask the customer to restart their router",
      ],
    },
  ];

  const EXAMPLES = [
    ...TOOL_EXAMPLES.map((t) => ({
      domain: t.domain,
      query: t.query,
      candidates: t.candidates,
    })),
    ...EXTRA_EXAMPLES,
  ];

  let activeExIdx = 0;
  let currentChoices = [];
  let isLive = false;

  const el = (id) => document.getElementById(id);

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  async function checkHealth() {
    const pill = el("liveStatus");
    const txt = el("liveText");
    try {
      const r = await fetch("/api/health");
      const j = await r.json();
      isLive = Boolean(j.live);
      if (isLive) {
        pill.classList.add("online");
        txt.textContent = "Live Model Ready";
      } else {
        pill.classList.remove("online");
        txt.textContent = "Model Starting...";
        setTimeout(checkHealth, 4000);
      }
    } catch {
      pill.classList.remove("online");
      txt.textContent = "Offline";
    }
  }

  function renderExamples() {
    el("examplesList").innerHTML = EXAMPLES.map((ex, i) => `
      <button class="example-btn ${i === activeExIdx ? "active" : ""}" data-idx="${i}">
        <div class="ex-tag">${escHtml(ex.domain)}</div>
        <div class="ex-title">${escHtml(ex.query)}</div>
      </button>
    `).join("");

    el("examplesList").querySelectorAll(".example-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeExIdx = Number(btn.dataset.idx);
        loadExample(EXAMPLES[activeExIdx]);
        renderExamples();
      });
    });
  }

  function renderChoices() {
    const box = el("choicesEditor");
    box.innerHTML = currentChoices.map((val, i) => `
      <div class="choice-row">
        <span class="choice-num mono">${i + 1}.</span>
        <input type="text" class="choice-input" data-idx="${i}" value="${escHtml(val)}" placeholder="Enter a possible action..." />
        <button class="remove-btn" data-idx="${i}" title="Remove">✕</button>
      </div>
    `).join("");

    box.querySelectorAll(".choice-input").forEach((inp) => {
      inp.addEventListener("input", (e) => {
        currentChoices[Number(e.target.dataset.idx)] = e.target.value;
      });
    });
    box.querySelectorAll(".remove-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        if (currentChoices.length <= 2) return;
        currentChoices.splice(Number(e.target.dataset.idx), 1);
        renderChoices();
      });
    });
  }

  function loadExample(ex) {
    el("situationInput").value = ex.query;
    currentChoices = [...ex.candidates];
    renderChoices();
    el("resultCard").classList.add("hidden");
  }

  function showResult(res) {
    el("resultCard").classList.remove("hidden");
    el("resultChoice").textContent = res.choice || res.system1_choice;
    el("resultConf").textContent = `${(res.confidence * 100).toFixed(1)}%`;
    el("resultTime").textContent = `${Math.round(res.latency_ms)} ms`;

    const entries = Object.entries(res.probs || {});
    el("rankedList").innerHTML = entries.map(([opt, p], i) => `
      <div class="ranked-item ${i === 0 ? "winner" : ""}">
        <div class="ranked-row">
          <span>${escHtml(opt)}</span>
          <strong class="mono">${(p * 100).toFixed(1)}%</strong>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, p * 100)}%"></div></div>
      </div>
    `).join("");
  }

  async function askSage() {
    const stateText = el("situationInput").value.trim();
    const options = currentChoices.map((s) => s.trim()).filter(Boolean);
    if (!stateText || options.length < 2) {
      el("actionHint").textContent = "Please enter a situation and at least 2 choices.";
      return;
    }
    const btn = el("askSageBtn");
    btn.disabled = true;
    btn.textContent = "Thinking...";
    el("actionHint").textContent = "Getting live decision from Sage...";

    try {
      const resp = await fetch("/api/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state_text: stateText, options }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      showResult(data);
      el("actionHint").textContent = "Live response received.";
    } catch (err) {
      el("actionHint").textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Ask Sage";
    }
  }

  el("addChoiceBtn").addEventListener("click", () => {
    currentChoices.push("");
    renderChoices();
  });

  el("newCustomBtn").addEventListener("click", () => {
    activeExIdx = -1;
    renderExamples();
    el("situationInput").value = "";
    currentChoices = ["", ""];
    renderChoices();
    el("resultCard").classList.add("hidden");
    el("situationInput").focus();
  });

  el("askSageBtn").addEventListener("click", askSage);

  if (EXAMPLES.length) loadExample(EXAMPLES[0]);
  renderExamples();
  checkHealth();
})();
