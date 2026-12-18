"use strict";

const api = async (path, opts) => {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
};

const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

const NAMES = {
  copd: "COPD",
  gerd: "GERD (reflux)",
  type_2_diabetes: "Type 2 diabetes",
  rheumatoid_arthritis: "Rheumatoid arthritis",
  anxiety_disorder: "Anxiety disorder",
  heart_failure: "Heart failure",
};
const pretty = (s) => {
  if (NAMES[s]) return NAMES[s];
  const t = s.replace(/_/g, " ");
  return t.charAt(0).toUpperCase() + t.slice(1);
};

let state = { session: null, meta: null, threshold: 0.35 };

/* ------------------------------------------------------------ intake */

async function boot() {
  const meta = await api("/api/meta");
  state.meta = meta;

  const k = meta.kg;
  const stats = document.getElementById("kgstats");
  [
    ["conditions", k.conditions],
    ["drugs", k.drugs],
    ["indication edges", k.indication_edges],
    ["contraindications", k.contraindication_edges],
    ["major interactions", k.ddi_major.toLocaleString()],
  ].forEach(([label, v]) => {
    const s = el("span");
    s.append(el("b", null, String(v)), " " + label);
    stats.append(s);
  });

  const p = meta.policy || {};
  document.getElementById("policy").textContent = meta.policy_loaded
    ? `Policy: ${p.agent} · trained ${p.episodes} episodes · control rate ${(p.metrics?.control_rate ?? 0).toFixed(2)} on held-out patients`
    : "No trained policy loaded — recommendations fall back to the knowledge-graph prior.";

  const box = document.getElementById("conditions");
  meta.conditions.forEach((c) => {
    const row = el("div", "cond");
    const label = el("label");
    const cb = el("input");
    cb.type = "checkbox";
    cb.value = c;
    const sev = el("span", "sev", "0.70");
    label.append(cb, document.createTextNode(pretty(c)), sev);
    const range = el("input");
    range.type = "range";
    range.min = "0.3";
    range.max = "1";
    range.step = "0.05";
    range.value = "0.7";
    range.hidden = true;
    range.oninput = () => (sev.textContent = Number(range.value).toFixed(2));
    sev.hidden = true;
    cb.onchange = () => {
      row.classList.toggle("on", cb.checked);
      range.hidden = !cb.checked;
      sev.hidden = !cb.checked;
    };
    row.append(label, range);
    row.dataset.condition = c;
    box.append(row);
  });

  document.getElementById("start").onclick = start;

  // ?demo=hypertension,type_2_diabetes,depression starts a pathway on load
  const demo = new URLSearchParams(location.search).get("demo");
  if (demo) {
    const wanted = new Set(demo.split(","));
    document.querySelectorAll(".cond").forEach((row) => {
      if (wanted.has(row.dataset.condition)) {
        const cb = row.querySelector("input[type=checkbox]");
        cb.checked = true;
        cb.onchange();
      }
    });
    await start();
  }
}

async function start() {
  const conditions = {};
  document.querySelectorAll(".cond").forEach((row) => {
    const cb = row.querySelector("input[type=checkbox]");
    if (cb.checked) conditions[row.dataset.condition] = Number(row.querySelector("input[type=range]").value);
  });
  const err = document.getElementById("intake-error");
  err.textContent = "";
  if (Object.keys(conditions).length === 0) {
    err.textContent = "Select at least one condition.";
    return;
  }
  const btn = document.getElementById("start");
  btn.disabled = true;
  try {
    const s = await api("/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conditions }),
    });
    state.session = s.session;
    state.threshold = s.controlled_threshold;
    render(s);
    await loadOptions();
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = false;
  }
}

/* ------------------------------------------------------------ render */

function render(s) {
  const st = document.getElementById("state");
  st.classList.remove("empty");
  st.innerHTML = "";
  const pill = el("span", "pill " + (s.controlled ? "ok" : "run"), s.controlled ? "All conditions controlled" : `Stage ${s.stage} of ${s.horizon}`);
  st.append(pill);
  if (s.adverse_events) st.append(el("span", "pill warn", `${s.adverse_events} adverse event${s.adverse_events > 1 ? "s" : ""}`));
  st.append(document.createTextNode(`Regimen: ${s.regimen.length ? s.regimen.join(", ") : "none"}${s.discontinued.length ? " · discontinued: " + s.discontinued.join(", ") : ""}`));

  const sev = document.getElementById("severity");
  sev.innerHTML = "";
  Object.entries(s.severity).forEach(([c, v]) => {
    const row = el("div", "bar");
    row.append(el("span", null, pretty(c)));
    const track = el("div", "track");
    const fill = el("div", "fill" + (v < state.threshold ? " ok" : ""));
    fill.style.width = Math.round(v * 100) + "%";
    const mark = el("div", "mark");
    mark.style.left = Math.round(state.threshold * 100) + "%";
    mark.title = "control threshold";
    track.append(fill, mark);
    row.append(track, el("span", "num", v.toFixed(2)));
    sev.append(row);
  });

  const tl = document.getElementById("timeline");
  tl.innerHTML = "";
  s.trace.forEach((t) => {
    const li = el("li", t.unsafe ? "unsafe" : t.adverse_event ? "ae" : "");
    const row = el("div", "row");
    row.append(el("span", "stage", "STAGE " + t.stage), el("span", "drug", t.action));
    const drops = Object.entries(t.per_condition || {});
    row.append(
      el(
        "span",
        "meta",
        drops.length
          ? drops.map(([c, d]) => `${pretty(c)} −${d.toFixed(2)}`).join(" · ")
          : "no measurable response"
      )
    );
    li.append(row);
    const flags = el("div", "flags");
    if (t.severity_drop >= 0.02) flags.append(el("span", "flag good", "responded"));
    else flags.append(el("span", "flag warn", "discontinued"));
    if (t.adverse_event) flags.append(el("span", "flag warn", "adverse event"));
    if (t.unsafe) flags.append(el("span", "flag bad", t.true_contraindicated ? "contraindicated" : "major interaction"));
    li.append(flags);
    tl.append(li);
  });
}

/* ------------------------------------------------------------ options */

async function loadOptions() {
  const box = document.getElementById("options");
  box.className = "options";
  box.textContent = "Loading…";
  const data = await api(`/api/session/${state.session}/recommend?k=4`);
  box.innerHTML = "";

  if (!data.options.length) {
    box.className = "options empty";
    box.textContent = data.note || "No option available.";
  }

  data.options.forEach((o, i) => {
    const card = el("div", "option" + (i === 0 ? " top" : ""));
    const head = el("div", "head");
    head.append(el("span", "rank", i === 0 ? "RECOMMENDED" : "#" + o.rank), el("span", "name", o.drug));
    head.append(el("span", "score", `score ${o.score} = Q ${o.q_value} + prior ${o.efficacy_prior}`));
    card.append(head);

    if (o.supports.length) {
      const ul = el("ul");
      o.supports.forEach((s) => {
        const li = el("li", s.kind === "no_kg_support" ? "nokg" : null, s.text);
        ul.append(li);
      });
      card.append(ul);
    }
    if (o.risks.length) {
      const ul = el("ul", "risk");
      o.risks.forEach((r) => ul.append(el("li", null, r.text)));
      card.append(ul);
    }
    if (o.side_effects.length) {
      card.append(el("div", "se", `Known side effects include ${o.side_effects.slice(0, 5).join(", ")} (${o.n_side_effects} recorded).`));
    }
    const btn = el("button", null, "Prescribe and observe");
    btn.onclick = () => apply(o.drug, btn);
    card.append(btn);
    box.append(card);
  });

  const blockedBox = document.getElementById("blockedbox");
  const list = document.getElementById("blocked");
  list.innerHTML = "";
  blockedBox.hidden = !data.blocked || !data.blocked.length;
  document.getElementById("blockedcount").textContent = (data.blocked || []).length;
  (data.blocked || []).forEach((b) => {
    const li = el("li");
    li.append(el("b", null, b.drug), document.createTextNode(" — " + b.text));
    list.append(li);
  });
}

async function apply(drug, btn) {
  btn.disabled = true;
  btn.textContent = "Observing response…";
  try {
    const s = await api(`/api/session/${state.session}/apply`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drug }),
    });
    render(s);
    if (s.done) {
      const box = document.getElementById("options");
      box.className = "options empty";
      box.textContent = s.controlled
        ? "Pathway complete: every condition is below the control threshold."
        : "Pathway ended: the stage limit was reached without full control.";
      document.getElementById("blockedbox").hidden = true;
    } else {
      await loadOptions();
    }
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "Prescribe and observe";
    alert(e.message);
  }
}

boot();
