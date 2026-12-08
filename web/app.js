"use strict";
const byId = id => document.getElementById(id);
const percent = n => (100 * n).toFixed(2) + "%";
const number = n => Number(n).toLocaleString("en-US", {maximumFractionDigits: 2});
function element(tag, value) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
}
async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = Array.isArray(body.detail) ? body.detail[0]?.msg : body.detail;
    throw new Error(detail || "Request failed (" + res.status + ").");
  }
  return res;
}
function table(headers, rows) {
  const wrap = element("div");
  wrap.className = "table-wrap";
  const grid = element("table");
  const head = grid.createTHead().insertRow();
  headers.forEach(h => head.append(element("th", h)));
  const body = grid.createTBody();
  rows.forEach(values => {
    const row = body.insertRow();
    values.forEach(value => row.insertCell().textContent = value);
  });
  wrap.append(grid);
  return wrap;
}
const names = {Dummy:"Dummy (majority)", MultinomialNB:"Multinomial Naive Bayes", LogisticRegression:"Logistic regression"};
function renderAssessment(data) {
  const cards = [
    ["Accuracy", percent(data.test.accuracy), "Held-out test set"],
    ["Spam F1", data.test.spam["f1-score"].toFixed(4), "Positive class"],
    ["Clean dataset", number(data.audit.clean_rows), "Unique messages"],
    ["Test support", number(data.test["macro avg"].support), "Held-out messages"]
  ];
  byId("metrics").replaceChildren(...cards.map(([title, value, subtitle]) => {
    const card = element("div");
    card.className = "metric";
    card.append(element("span", title), element("strong", value), element("small", subtitle));
    return card;
  }));
  const scores = Object.entries(data.cv_spam_f1);
  byId("cv").replaceChildren(table(["Candidate","Mean","SD", ...scores[0][1].folds.map((_,i) => "Fold " + (i+1))],
    scores.map(([key,v]) => [names[key], ...[v.mean,v.std,...v.folds].map(n => n.toFixed(4))])));
  byId("matrix").replaceChildren(table(["Actual ↓", ...data.labels.map(s => "Pred. " + s)],
    data.labels.map((s,i) => [s,...data.confusion_matrix[i]])));
  byId("errors").replaceChildren(table(["Error","Count","Spam score range"],
    data.errors.map(e => [e.actual + " → " + e.predicted, e.count, percent(e.min) + " – " + percent(e.max)])));
  byId("distribution").replaceChildren(table(["Partition","Ham","Spam","Spam share"],
    Object.entries(data.classes).map(([key,c]) => [key,number(c.ham),number(c.spam),percent(c.spam/(c.ham+c.spam))])));
  function lengths() {
    const rows = data.lengths.filter(r => r.unit === byId("unit").value);
    byId("lengths").replaceChildren(table(["Statistic","Ham","Spam"], rows.map(r => [r.statistic,number(r.ham),number(r.spam)])));
  }
  byId("unit").onchange = lengths;
  lengths();
  byId("audit").textContent = number(data.audit.raw_rows) + " source records · " + number(data.audit.repeated_message_rows) +
    " repeated rows · " + number(data.audit.conflicting_rows) + " conflicting rows.";
}
async function populate(path, target, render) {
  try { render(await (await request(path)).json()); }
  catch (error) { byId(target).textContent = error.message; }
}
populate("/analytics","metrics", renderAssessment);
populate("/model","model", m => {
  byId("model").textContent = [names[m.classifier], "TF-IDF · " + number(m.features) + " features"].join("   /   ");
});
populate("/health","status", h => {
  byId("status").textContent = h.status === "ready" ? "Service ready" : h.status;
  byId("status").className = h.status;
});

const links = [...document.querySelectorAll("nav a")];
function highlight() {
  const active = [...document.querySelectorAll("main section")].reverse().find(s => s.getBoundingClientRect().top <= 90);
  links.forEach(a => a.classList.toggle("current", a.hash === "#" + (active?.id || "overview")));
}
addEventListener("scroll", highlight, {passive:true});
highlight();

const sms = byId("sms");
let revision = 0;
function edit() {
  revision++;
  byId("count").textContent = [...sms.value].length + " / 4096";
  sms.setCustomValidity("");
  byId("label").textContent = "Awaiting message";
  byId("bars").replaceChildren();
  byId("single-error").textContent = "";
  byId("explanation").textContent = "Classify a message to inspect its strongest indicators.";
}
sms.oninput = edit;
document.querySelectorAll(".sample").forEach(b => b.onclick = () => {
  sms.value = b.dataset.text;
  edit();
  sms.focus();
});
function renderExplanation(data) {
  const columns = element("div");
  columns.className = "columns";
  for (const label of ["spam","ham"]) {
    const group = element("div");
    group.append(element("h3", "Strongest " + label + " indicators"));
    group.append(data[label].length ? table(["Feature","TF-IDF","Weight","Contribution"],
      data[label].map(t => [t.term,...[t.tfidf,t.coefficient,t.contribution].map(v => v.toFixed(3))])) :
      element("p","No matched features favor " + label + "."));
    columns.append(group);
  }
  byId("explanation").replaceChildren(element("p", data.matched_features + " matched features · Intercept " +
    data.intercept.toFixed(3) + " · Total spam log-odds " + data.spam_log_odds.toFixed(3)), columns);
}
byId("single").onsubmit = async event => {
  event.preventDefault();
  if (!sms.value.trim()) {
    sms.setCustomValidity("Enter a nonblank message.");
    sms.reportValidity();
    return;
  }
  edit();
  const version = revision;
  const options = {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:sms.value})};
  const button = byId("classify");
  button.disabled = true;
  button.textContent = "Classifying…";
  try {
    const prediction = await (await request("/predict", options)).json();
    refreshHistory();
    if (version !== revision) return;
    byId("label").textContent = prediction.label === "spam" ? "Spam" : "Ham · legitimate";
    for (const [label,value] of Object.entries(prediction.probabilities)) {
      const bar = element("div", label);
      bar.className = "bar";
      const progress = element("progress");
      progress.max = 1;
      progress.value = value;
      progress.setAttribute("aria-label", label + " probability");
      bar.append(element("span", percent(value)),progress);
      byId("bars").append(bar);
    }
    byId("explanation").textContent = "Calculating contributions…";
    const evidence = await (await request("/explain", options)).json();
    if (version === revision) renderExplanation(evidence);
  } catch (error) {
    if (version === revision) {
      byId("single-error").textContent = error.message;
      byId("explanation").textContent = "Explanation unavailable.";
    }
  } finally { button.disabled = false; button.textContent = "Classify message →"; }
};

const fileInput = byId("csv"), download = byId("download");
function clearBatch() {
  if (download.hasAttribute("href")) URL.revokeObjectURL(download.href);
  download.removeAttribute("href");
  download.hidden = true;
  byId("batch-status").textContent = "";
}
fileInput.onchange = clearBatch;
byId("upload").onsubmit = async event => {
  event.preventDefault();
  clearBatch();
  const file = fileInput.files[0];
  if (!file || file.size > 1048576) {
    byId("batch-status").textContent = "Choose a CSV file of at most 1 MiB.";
    return;
  }
  byId("batch-btn").disabled = fileInput.disabled = true;
  byId("batch-status").textContent = "Processing records…";
  try {
    const res = await request("/batch", {method:"POST",headers:{"Content-Type":"text/csv"},body:file});
    download.href = URL.createObjectURL(await res.blob());
    download.hidden = false;
    refreshHistory();
    byId("batch-status").textContent = "Classification complete. Rows follow input order.";
  } catch (error) { byId("batch-status").textContent = error.message; }
  finally { byId("batch-btn").disabled = fileInput.disabled = false; }
};


let historyPage = 1;
let historyFilters = new URLSearchParams();
let historyRequest = 0;
async function refreshHistory() {
  const revision = ++historyRequest;
  const params = new URLSearchParams(historyFilters);
  byId("history-export").href = "/history/export?" + params;
  params.set("page", historyPage);
  byId("history-error").textContent = "";
  try {
    const data = await (await request("/history?" + params)).json();
    if (revision !== historyRequest) return;
    const pages = Math.max(1, Math.ceil(data.matched / 20));
    if (historyPage > pages) {
      historyPage = pages;
      return refreshHistory();
    }
    byId("history-summary").textContent = [
      number(data.total) + " scanned", number(data.spam) + " spam", number(data.ham) + " ham",
      percent(data.spam_rate) + " spam rate", data.enabled ? "Recording enabled" : "Recording disabled"
    ].join(" · ");
    byId("history-results").replaceChildren(data.items.length ? table(
      ["ID","UTC time","Masked message","Label","Ham","Spam","Inference (ms)","Source"],
      data.items.map(r => [r.id,r.timestamp.slice(0,19).replace("T"," "),r.masked_message,r.label,
        percent(r.probability_ham),percent(r.probability_spam),r.inference_ms.toFixed(3),r.source])
    ) : element("p","No matching predictions."));
    byId("history-page").textContent = "Page " + historyPage + " of " + pages + " · " + data.matched + " matching";
    byId("previous").disabled = historyPage <= 1;
    byId("next").disabled = historyPage >= pages;
    byId("clear-history").disabled = !data.total;
  } catch (error) {
    if (revision !== historyRequest) return;
    byId("history-results").replaceChildren();
    byId("history-page").textContent = "";
    byId("history-error").textContent = error.message;
  }
}
byId("history-filters").onsubmit = event => {
  event.preventDefault();
  historyFilters = new URLSearchParams();
  for (const [key,value] of new FormData(event.target)) {
    if (value) historyFilters.set(key,value);
  }
  historyPage = 1;
  refreshHistory();
};
byId("previous").onclick = () => { historyPage--; refreshHistory(); };
byId("next").onclick = () => { historyPage++; refreshHistory(); };
byId("clear-history").onclick = async () => {
  if (!window.confirm("Permanently clear all prediction history, including rows outside these filters?")) return;
  try {
    await request("/history", {method:"DELETE",headers:{"Content-Type":"application/json"},body:'{"confirm":true}'});
    historyPage = 1;
    await refreshHistory();
  } catch (error) { byId("history-error").textContent = error.message; }
};
refreshHistory();
