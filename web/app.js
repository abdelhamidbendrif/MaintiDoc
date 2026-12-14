"use strict";

const $ = id => document.getElementById(id);
const mobile = matchMedia("(max-width:800px)");
const MAX_PHOTO_BYTES = 2 * 1024 * 1024;
const photoTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const labels = {
  partial: "Réponse partielle",
  unknown_code: "Code inconnu",
  ambiguous: "Précision nécessaire",
  cancelled: "Demande annulée",
  table_error: "Tableau illisible",
  runtime_error: "Service indisponible",
  greeting: "Bienvenue",
  answered: "Réponse documentée",
  insufficient_evidence: "Informations insuffisantes",
  needs_clarification: "Précision requise",
  awaiting_approval: "Brouillon à valider",
  ticket_created: "Ticket créé",
  read_complete: "Résultats de maintenance",
  rejected: "Brouillon rejeté",
  access_denied: "Accès refusé",
  citation_rejected: "Source à vérifier",
  invalid_input: "Vérifiez les informations saisies",
};
let account = null;
let busy = false;
let pdfLimit = 12 * 1024 * 1024;

let activeTab = "manual";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action, className = "secondary") {
  const control = element("button", text, className);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  };
  if (account && data !== undefined && path !== "/api/login") {
    options.headers["X-Conversation-ID"] = account.conversation_id;
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    if (result.status === "runtime_error" && result.answer) return result;
    const message = result.message || labels[result.status] || "Le service est indisponible.";
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return result;
}


let pending = null;
let preview = "";
const messages = {
  manual: $("status-text"), maintenance: $("maintenance-status"), docs: $("version"),
};
function status(text, tab = activeTab, error = false) {
  const node = messages[tab];
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle("error", error);
}

function sidebar(open) {
  $("workspace").classList.toggle("closed", !open);
  $("main").inert = mobile.matches && open;
}
mobile.onchange = () => sidebar(!mobile.matches);
$("expand").onclick = () => { sidebar(true); $("collapse").focus(); };
$("collapse").onclick = $("shade").onclick = () => { sidebar(false); $("expand").focus(); };
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("main").inert && !document.querySelector("dialog[open]")) $("collapse").click();
});

function selectTab(name) {
  activeTab = name;
  for (const tab of document.querySelectorAll("[data-tab]")) {
    const selected = tab.dataset.tab === name;
    tab.setAttribute("aria-pressed", selected);
    $(tab.dataset.tab + "-tab").hidden = !selected;
    if (selected) $("section-title").textContent = tab.textContent;
  }
  if (mobile.matches) sidebar(false);
  if (name === "manual") resizeInput();
}
async function loadLibrary() {
  const session = account;
  const library = await api("/api/library");
  if (session !== account) return;
  const documents = $("library-documents");
  documents.replaceChildren();
  const entries = library.san ? [null, ...library.documents] : library.documents;
  for (const doc of entries) {
    const id = doc?.document_id || null;
    const row = element("div", undefined, "library-entry");
    row.append(button(doc ? doc.name : "Manuel de maintenance SAN", () => openManual(1, doc)));
    if (id === (account.document?.document_id || null)) {
      row.append(element("small", "Actif dans la discussion", "library-active"));
    } else if (account.mode === "live") {
      row.append(button("Utiliser dans la discussion", async () => {
        if (busy) return;
        setBusy(true);
        try {
          const result = await api("/api/library/activate", {document_id: id});
          account.document = result.document;
          showDocument();
          await loadLibrary();
        } catch (error) {
          status(error.message, "docs", true);
        } finally { setBusy(false); }
      }));
    }
    documents.append(row);
  }
  if (!entries.length) documents.append(element("p", "Aucun PDF disponible.", "muted"));
  const photos = $("library-photos");
  const queued = $("photo").files[0];
  const items = library.photos.map(photo => ({
    name: photo.name, src: "/api/library/photos/" + encodeURIComponent(photo.id),
  }));
  if (queued && preview) items.unshift({name: queued.name + " · À envoyer", src: preview});
  photos.replaceChildren(element("h2", "Images"));
  photos.hidden = !items.length;
  for (const {name, src} of items) {
    const opener = button("", () => showFigure(src, name), "library-photo");
    const thumbnail = element("img");
    thumbnail.src = src;
    thumbnail.alt = "";
    thumbnail.loading = "lazy";
    opener.append(thumbnail, element("span", name));
    photos.append(opener);
  }
}

async function openManual(page = 1, document = account?.document) {
  const session = account;
  selectTab("docs");
  $("pdf").hidden = true;
  try {
    await loadLibrary();
    const doc = document ? "?doc=" + encodeURIComponent(document.document_id) : "";
    const info = await api("/api/manual" + doc);
    if (session !== account) return;
    const id = info.document_id || info.id;
    $("document-title").textContent = info.name || "Manuel de maintenance SAN";
    status(id + " · SHA-256 " + (info.document_sha256?.slice(0,12) || info.version), "docs");
    const number = Number(page);
    $("pdf-link").hidden = Boolean(document);
    if (!document) $("pdf-link").href = "/api/manual.pdf#page=" + number;
    $("paging").hidden = false;
    $("page-number").textContent = number + " / " + info.pages;
    $("previous").disabled = number <= 1;
    $("next").disabled = number >= info.pages;
    $("previous").onclick = () => openManual(number - 1, document);
    $("next").onclick = () => openManual(number + 1, document);
    $("pdf").alt = "Page " + number + " du document";
    $("pdf").onerror = () => status("Page indisponible. Réessayez après la fin du traitement.", "docs", true);
    $("pdf").src = "/api/manual?page=" + number + (doc ? "&" + doc.slice(1) : "");
    $("paper").scrollTop = 0;
    $("pdf").hidden = false;
  } catch (error) {
    status(error.message, "docs", true);
  }
}
for (const tab of document.querySelectorAll("[data-tab]")) {
  tab.onclick = () => tab.dataset.tab === "docs" ? openManual() : selectTab(tab.dataset.tab);
}

function resizeInput() {
  const input = $("question");
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
}
function updateAttachment() {
  const file = $("photo").files[0];
  const live = account?.mode === "live";
  $("attach-photo").hidden = !live || Boolean(pending);
  $("attach-photo").disabled = $("remove-photo").disabled = busy;
  $("attachment").hidden = !file;
  $("upload-note").hidden = account?.provider !== "groq";
  if (preview) URL.revokeObjectURL(preview);
  preview = file ? URL.createObjectURL(file) : "";
  if (preview) $("preview").src = preview;
  else $("preview").removeAttribute("src");
}

function fileSize(bytes) {
  return bytes < 1024 * 1024 ? (bytes / 1024).toFixed(1) + " Kio" : (bytes / (1024 * 1024)).toFixed(1) + " Mio";
}

function showDocument() {
  const doc = account?.document;
  $("active-document").hidden = !doc;
  $("examples").hidden = Boolean(doc);
  const warning = $("document-warning");
  warning.textContent = "";
  warning.hidden = true;
  if (!doc) return;
  $("open-document").textContent = doc.name + " · " + fileSize(doc.size) + " · " + doc.pages + " p.";
  $("open-document").onclick = () => openManual(1, doc);
  warning.textContent = [
    doc.without_text ? doc.without_text + " page(s) sans texte exploitable. L’OCR automatique est indisponible." : "",
    doc.truncated ? "L’index couvre une partie du texte du PDF." : "",
    doc.coverage?.visual_candidate_pages > doc.coverage?.indexed_visual_pages
      ? "Certaines illustrations sont chargées à la demande depuis leur page." : "",
  ].filter(Boolean).join(" ");
  warning.hidden = !warning.textContent;
}
function setBusy(value) {
  busy = value;
  $("provider-select").disabled = busy || Boolean(pending);
  $("new").disabled = $("new-review").disabled = busy;
  $("remove-document").disabled = busy || Boolean(pending);
  $("send-question").disabled = busy || pending === "awaiting_approval";
  $("question").maxLength = 2000;
  $("question").placeholder = pending === "needs_clarification" ? "Quel code est affiché ? Ex. AL-04"
    : account?.mode === "replay" ? "Choisissez une question d’exemple…"
      : account?.document ? "Posez une question sur ce PDF…" : "Posez une question sur le manuel…";
  for (const id of ["read-records","approve","reject","logout"]) $(id).disabled = busy;
  $("ticket-form").querySelector("button").disabled = busy || Boolean(pending);
  $("read-records").disabled = busy || Boolean(pending);
  updateAttachment();
}
function resetChat() {
  for (const img of $("thread").querySelectorAll(".user img")) URL.revokeObjectURL(img.src);
  $("thread").replaceChildren();
  $("manual-tab").classList.remove("active");
  $("ask-form").reset();
  $("provider-select").value = account?.provider || "ollama";
  updateAttachment();
  status("", "manual");
  selectTab("manual");
}
$("new").onclick = $("new-review").onclick = async () => {
  if (busy || !account) return;
  const review_id = account.pending?.review_id;
  if (review_id && !confirm("Abandonner ce brouillon et commencer une nouvelle discussion ?")) return;
  setBusy(true);
  try {
    const fresh = await api("/api/new", {conversation_id: account.conversation_id, review_id});
    showAccount(fresh);
    $("question").focus();
  } catch (error) {
    if (error.status === 401) showAccount(null);
    else if ($("review").open) $("review-status").textContent = error.message;
    else status(error.message,activeTab,true);
  } finally { setBusy(false); }
};

function showAccount(data) {
  account = data;
  pending = data?.pending?.status;
  document.querySelectorAll("dialog").forEach(dialog => dialog.close());
  $("login-view").hidden = !!data;
  $("workspace").hidden = !data;
  $("records").replaceChildren();
  $("pdf").removeAttribute("src");
  $("pdf-link").removeAttribute("href");
  $("paging").hidden = true;
  $("pdf").hidden = true;
  $("ticket-form").reset();
  $("draft").replaceChildren();
  $("diagnostic").textContent = "";
  $("metrics").textContent = $("settings-error").textContent = "";
  for (const key of Object.keys(messages)) status("", key);
  resetChat();
  showDocument();
  sidebar(!mobile.matches);
  setBusy(false);
  if (!data) return;
  $("account").textContent = data.actor;
  $("avatar").textContent = data.actor[0].toUpperCase();
  $("identity").textContent = data.actor + " · " + data.equipment;
  $("connection").textContent = data.mode === "live" ? "Direct · recherche active" : "Démo · exemples enregistrés";
  $("equipment").value = data.equipment;
  $("ticket-form").hidden = !data.can_write;
  const prompts = [data.examples[2], data.examples[1], data.examples[0]];
  [...$("examples").children].forEach((control, index) => {
    const item = prompts[index];
    control.hidden = !item;
    if (!item) return;
    control.title = item.question;
    control.onclick = () => {
      $("question").value = item.question;
      resizeInput();
      $("question").focus();
    };
  });
  for (const turn of data.history) {
    addTurn("user").textContent = turn.question;
    renderAnswer(turn.result);
  }
  if (pending === "awaiting_approval") {
    selectTab("maintenance");
    renderMaintenance(data.pending);
  } else if (pending && !data.history.length) renderAnswer(data.pending);
}

function appendInline(node, line) {
  for (const piece of line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g)) {
    if (piece.startsWith("**") && piece.endsWith("**")) node.append(element("strong",piece.slice(2,-2)));
    else if (piece.startsWith("`") && piece.endsWith("`")) node.append(element("code",piece.slice(1,-1)));
    else node.append(piece);
  }
}
// Le texte du modèle reste du texte, même lorsqu’il contient des balises HTML.
function markdown(parent, text) {
  const lines = text.split(/\r?\n/);
  const cells = line => line.trim().replace(/^\||\|$/g, "").split("|");
  let list;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const item = line.match(/^\s*([-*]|\d+\.)\s+(.+)/);
    if (item) {
      const type = item[1].endsWith(".") ? "ol" : "ul";
      if (list?.localName !== type) { list = element(type); parent.append(list); }
      const li = element("li");
      appendInline(li, item[2]);
      list.append(li);
      continue;
    }
    list = null;
    if (line.startsWith("```")) {
      const code = [];
      while (++i < lines.length && !lines[i].startsWith("```")) code.push(lines[i]);
      parent.append(element("pre",code.join("\n")));
    } else if (line.includes("|") && /^\s*\|?\s*:?-{3,}:?\s*\|/.test(lines[i+1] || "")) {
      const wrap = element("div",undefined,"table");
      const table = element("table");
      const start = i;
      for (; i < lines.length && lines[i].includes("|"); i++) {
        if (i === start+1) continue;
        const row = table.insertRow();
        for (const value of cells(lines[i])) {
          const cell = element(i === start ? "th" : "td");
          appendInline(cell, value.trim());
          row.append(cell);
        }
      }
      i--;
      wrap.append(table);
      parent.append(wrap);
    } else if (line.trim()) {
      const heading = line.match(/^(#{1,6})\s+/);
      const node = element(heading ? "h" + heading[1].length : "p");
      appendInline(node,line.slice(heading?.[0].length || 0));
      parent.append(node);
    }
  }
}
function addTurn(kind) {
  $("manual-tab").classList.add("active");
  const turn = element("article", undefined, kind);
  $("thread").append(turn);
  return turn;
}

function nearBottom() {
  const thread = $("thread");
  return thread.scrollHeight - thread.scrollTop - thread.clientHeight < 72;
}

function iconButton(label, path, action, className) {
  const control = button("", action, className);
  control.title = label;
  control.setAttribute("aria-label", label);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  const shape = document.createElementNS(svg.namespaceURI, "path");
  shape.setAttribute("d", path);
  svg.append(shape);
  control.append(svg);
  return control;
}

function showFigure(src, caption) {
  $("figure-title").textContent = caption;
  $("figure-large").alt = caption;
  $("figure-large").src = src;
  $("figure-viewer").classList.remove("zoomed");
  $("figure-zoom").setAttribute("aria-pressed", "false");
  $("figure-zoom").textContent = "Agrandir";
  $("figure-viewer").showModal();
}
$("figure-close").onclick = () => $("figure-viewer").close();
$("figure-zoom").onclick = () => {
  const zoomed = $("figure-viewer").classList.toggle("zoomed");
  $("figure-zoom").setAttribute("aria-pressed", zoomed);
  $("figure-zoom").textContent = zoomed ? "Réduire" : "Agrandir";
};

function renderAnswer(result) {
  const answer = result.answer || {};
  const follow = nearBottom();
  const turn = addTurn("reply");
  if (!["answered","greeting","partial","needs_clarification"].includes(result.status)) {
    turn.append(element("h2",labels[result.status] || result.status));
  }
  const documentName = result.document?.name || "Manuel SAN-LAB 2000";
  const claims = (answer.claims || []).map(claim => claim.text);
  const lines = [answer.message, ...claims, answer.clarification_question].filter(Boolean);
  if (answer.message) markdown(turn, answer.message);
  if (result.method === "structured alarm rows" && claims.length > 1) {
    const list = element("ul");
    for (const claim of claims) list.append(element("li", claim));
    turn.append(list);
  } else {
    for (const claim of claims) markdown(turn, claim);
  }
  if (answer.clarification_question) markdown(turn, answer.clarification_question);
  if (result.photo_observation) {
    const details = element("details", undefined, "sources");
    details.append(element("summary", "Observation de la photo"), element("p", result.photo_observation, "muted"));
    turn.append(details);
  }
  if (result.diagram) {
    const {source_id, figure_id} = result.diagram;
    const page = result.diagram.page || source_id.match(/:p(\d+):/)?.[1];
    const caption = figure_id + " · " + documentName + (page ? " · p. " + page : "");
    const image = element("img");
    image.alt = caption;
    image.src = "/api/citation?ref=" + encodeURIComponent(source_id);
    const figure = element("figure", undefined, "diagram");
    const zoom = button("", () => showFigure(image.src, caption), "figure-preview");
    zoom.setAttribute("aria-label", "Agrandir " + caption);
    zoom.append(image);
    figure.append(zoom, element("figcaption", caption), button("Ouvrir la page", () => openManual(page, result.document || null)));
    if (follow) image.addEventListener("load", () => { if (nearBottom()) $("thread").scrollTop = $("thread").scrollHeight; }, {once: true});
    turn.append(figure);
  }
  const sources = element("details", undefined,"sources");
  const refs = new Set();
  for (const claim of answer.claims || []) {
    const page = claim.source_id.match(/:p(\d+):/)?.[1];
    if (!refs.has(claim.source_id)) {
      refs.add(claim.source_id);
    }
    const proof = element("details", undefined, "proof");
    const figure = claim.source_id === result.diagram?.source_id ? " · " + result.diagram.figure_id : "";
    const technical = element("details");
    technical.append(element("summary", "Référence technique"), element("code", claim.source_id));
    proof.append(element("summary", documentName + " · p. " + page + figure),
                 element("blockquote",claim.quote), button("Ouvrir la page", () => openManual(page, result.document || null)), technical);
    sources.append(proof);
  }
  if (refs.size) {
    const pages = [...new Set([...refs].map(id => id.split(":")[1].slice(1)))];
    sources.prepend(element("summary","Sources · p. " + pages.join(", ")));
    turn.append(sources);
  }
  if (lines.length) {
    const feedback = element("small", "", "copy-status");
    feedback.setAttribute("role", "status");
    const copy = iconButton("Copier la réponse", "M8 8h12v12H8z M16 4H4v12", async () => {
      try {
        const sourceLabels = [...refs].map(ref => result.document ? result.document.name + " · " + ref : ref);
        await navigator.clipboard.writeText([...lines,...sourceLabels].join("\n"));
        feedback.textContent = "Copié";
      } catch { feedback.textContent = "Copie indisponible"; }
    },"copy");
    turn.append(copy, feedback);
  }
  if (follow) $("thread").scrollTop = $("thread").scrollHeight;
}

function renderMaintenance(result) {
  const panel = $("records");
  if (result.records) {
    panel.replaceChildren();
    const history = result.records.get_equipment_history.history;
    const tickets = result.records.get_open_tickets.tickets;
    panel.append(element("h3","Historique"));
    for (const row of history) {
      const article = element("article",row.summary);
      article.prepend(element("p",row.event_date + " · " + row.record_id,"muted"));
      panel.append(article);
    }
    panel.append(element("h3","Tickets ouverts (" + tickets.length + ")"));
    for (const ticket of tickets) {
      const details = element("details");
      details.append(element("summary",ticket.title),element("p",ticket.description),element("small",ticket.ticket_id));
      panel.append(details);
    }
  }
  if (result.draft) {
    const draft = result.draft;
    $("draft").replaceChildren(element("p",draft.equipment_id),element("strong",draft.title),element("p",draft.description));
    $("review-status").textContent = "";
    $("review").showModal();
  } else {
    $("review").close();
    if (result.ticket) {
      $("ticket-form").reset();
      panel.replaceChildren(element("h3","Ticket créé"),element("p",result.ticket.title),element("small",result.ticket.ticket_id));
    } else if (!result.records) status(labels[result.status] || result.message || result.status, "maintenance");
  }
}

async function operate(path, payload, tab) {
  if (busy) return false;
  setBusy(true);
  const session = account;
  const reviewing = $("review").open;
  if (reviewing) $("review-status").textContent = "Traitement en cours…";
  const document = account.document?.name || "le manuel SAN";
  status(tab === "manual"
    ? (payload.photo ? "Analyse de la photo, puis recherche documentaire…" : "Recherche dans " + document + " et préparation de la réponse…")
    : "Traitement en cours…",tab);
  try {
    const result = await api(path,payload);
    if (account !== session) return false;
    pending = ["needs_clarification","awaiting_approval"].includes(result.status) ? result.status : null;
    account.pending = pending ? result : null;
    if (result.diagnostics) $("diagnostic").textContent = JSON.stringify(result.diagnostics, null, 2);
    if (result.status === "runtime_error") {
      status(result.message || result.answer?.message || "Le traitement a échoué. Réessayez.", tab, true);
      return false;
    }
    status("",tab);
    if (tab === "manual") renderAnswer(result);
    else renderMaintenance(result);
    return true;
  } catch (error) {
    if (account !== session) return false;
    if (error.status === 401) showAccount(null);
    else if (reviewing) $("review-status").textContent = error.message;
    else status(error.message,tab,true);
    return false;
  } finally {
    setBusy(false);
  }
}

$("question").oninput = resizeInput;
$("ask-form").onsubmit = async event => {
  event.preventDefault();
  const field = $("question");
  const question = field.value.trim();
  if (busy || !question || pending === "awaiting_approval") return;
  const session = account;
  const turn = addTurn("user");
  turn.textContent = question;
  const photo = $("photo").files[0];
  const example = !account.document && account.examples.find(item => item.question === question);
  const data = {question, visual_hint: photo ? "" : example?.visual_hint || ""};
  field.value = "";
  resizeInput();
  field.focus();
  $("thread").scrollTop = $("thread").scrollHeight;
  if (photo) {
    setBusy(true);
    try {
      data.photo = await encodePhoto(photo);
      data.photo_name = photo.name.slice(0, 200);
      const img = element("img");
      img.src = URL.createObjectURL(photo);
      img.alt = photo.name;
      turn.prepend(img);
    } catch (error) {
      status(error.message,"manual",true);
      turn.remove();
      field.value = question;
      return;
    } finally { setBusy(false); }
  }
  const ok = pending === "needs_clarification"
    ? await operate("/api/resume",{reply:question},"manual")
    : await operate("/api/ask",data,"manual");
  if (account !== session) return;
  if (ok) {
    $("photo").value = "";
    updateAttachment();
  } else {
    const img = turn.querySelector("img");
    if (img) URL.revokeObjectURL(img.src);
    turn.remove();
    if (!field.value) field.value = question;
    if (!$("thread").childElementCount) $("manual-tab").classList.remove("active");
    resizeInput();
  }
};
$("read-records").onclick = () => operate("/api/maintenance", {operation:"equipment_context",equipment_id:$("equipment").value},"maintenance");
$("ticket-form").onsubmit = event => {
  event.preventDefault();
  operate("/api/maintenance",{operation:"create_ticket",equipment_id:$("equipment").value,
    ...Object.fromEntries(new FormData(event.target))},"maintenance");
};
$("approve").onclick = () => operate("/api/resume",{reply:"approve",review_id:account.pending?.review_id},"maintenance");
$("reject").onclick = () => operate("/api/resume",{reply:"reject",review_id:account.pending?.review_id},"maintenance");
$("review").oncancel = event => { event.preventDefault(); $("reject").click(); };
$("settings").onclick = () => { $("preferences").showModal(); refreshMetrics(); };
document.querySelector(".close").onclick = () => $("preferences").close();
$("refresh-metrics").onclick = refreshMetrics;
async function refreshMetrics() {
  try {
    const metrics = await api("/api/metrics");
    if (!account) return;
    const entries = [
      ["Requêtes", metrics.requests], ["Accès refusés", metrics.denied],
      ["Erreurs", metrics.errors], ["Latence p95", metrics.p95_ms + " ms"],
    ];
    $("metrics").replaceChildren(...entries.map(([name, value]) => {
      const entry = element("div");
      entry.append(element("dt", name), element("dd", value));
      return entry;
    }));
  } catch (error) {
    if (error.status === 401) showAccount(null);
  }
}

function encodePhoto(file) {
  if (file.size > MAX_PHOTO_BYTES) return Promise.reject(new Error("La photo dépasse 2 Mio."));
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("La photo ne peut pas être lue."));
    reader.readAsDataURL(file);
  });
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = form.querySelector("button[type=submit]");
  const data = Object.fromEntries(new FormData(form));
  submit.disabled = true;
  $("login-error").hidden = true;
  try {
    showAccount(await api("/api/login", data));
  } catch (error) {
    $("login-error").textContent = error.message;
    $("login-error").hidden = false;
  } finally {
    form.elements.password.value = "";
    submit.disabled = false;
  }
});

$("logout").addEventListener("click", async () => {
  try {
    await api("/api/logout", {});
    showAccount(null);
  } catch (error) {
    $("settings-error").textContent = error.message;
  }
});

$("provider-select").addEventListener("change", async (event) => {
  const control = event.currentTarget;
  const session = account;
  if (!session) return;
  if (busy) {
    control.value = session.provider;
    return;
  }
  setBusy(true);
  const errorText = $("status-text");
  errorText.hidden = true;
  try {
    const result = await api("/api/model", {provider: control.value});
    if (session === account) session.provider = result.provider;
  } catch (error) {
    if (session !== account) return;
    control.value = session.provider;
    if (error.status === 401) {
      showAccount(null);
      $("login-error").textContent = error.message;
      $("login-error").hidden = false;
    } else {
      errorText.textContent = error.status === 404
        ? "Redémarrez le serveur MaintiDoc, puis rechargez la page pour changer de modèle."
        : error.message;
      errorText.hidden = false;
    }
  } finally {
    setBusy(false);
  }
});

function toggleAttachments(open) {
  $("attach-menu").hidden = !open;
  $("attach-photo").setAttribute("aria-expanded", String(open));
  if (open) $("attach-menu").querySelector("button").focus();
}
$("attach-photo").onclick = () => toggleAttachments($("attach-menu").hidden);
for (const choice of $("attach-menu").querySelectorAll("button")) {
  choice.onclick = () => {
    toggleAttachments(false);
    $("attach-photo").focus();
    $("photo").accept = choice.dataset.fileType;
    $("photo").click();
  };
}
$("attach-wrap").onkeydown = event => {
  if (event.key === "Escape" && !$("attach-menu").hidden) {
    toggleAttachments(false);
    $("attach-photo").focus();
  }
};
document.addEventListener("click", event => {
  if (!$("attach-wrap").contains(event.target)) toggleAttachments(false);
});

async function attachPdf(file) {
  if (file.size > pdfLimit) {
    status("Le PDF dépasse " + fileSize(pdfLimit) + ".", "manual", true);
    return;
  }
  const stages = {
    uploading: "Téléversement",
    extracting: "Extraction du texte, des tableaux et des visuels",
    indexing: "Indexation pour la recherche",
  };
  const label = file.name + " · " + fileSize(file.size);
  const session = account;
  setBusy(true);
  status(stages.uploading + " · " + label, "manual");
  const poll = setInterval(async () => {
    try {
      const state = await api("/api/pdf");
      if (account === session && busy && stages[state.stage]) status(stages[state.stage] + " · " + label, "manual");
    } catch { /* The upload request reports the final error. */ }
  }, 700);
  try {
    const response = await fetch("/api/pdf", {
      method: "POST",
      headers: {
        "Content-Type": file.type || "application/pdf",
        "X-Document-Name": encodeURIComponent(file.name),
        "X-Conversation-ID": session.conversation_id,
      },
      body: file,
    });
    const result = await response.json();
    if (account !== session) return;
    if (!response.ok) throw new Error(result.message || "Ce PDF n’a pas pu être indexé.");
    account.document = result.document;
    showDocument();
    status("PDF prêt. Posez votre question.", "manual");
    $("question").focus();
  } catch (error) {
    if (account === session) status(error.message, "manual", true);
  } finally {
    clearInterval(poll);
    setBusy(false);
  }
}

$("remove-document").onclick = async () => {
  if (!account || busy) return;
  setBusy(true);
  try {
    await api("/api/pdf/remove", {});
    account.document = null;
    showDocument();
    status("PDF retiré. La recherche reprend dans le manuel SAN.", "manual");
  } catch (error) {
    status(error.message, "manual", true);
  } finally { setBusy(false); }
};

$("photo").addEventListener("change", async (event) => {
  const input = event.currentTarget;
  const file = input.files[0];
  if (file && (file.type === "application/pdf" || /\.pdf$/i.test(file.name))) {
    input.value = "";
    await attachPdf(file);
  } else if (file?.type && !photoTypes.has(file.type)) {
    input.value = "";
    status("Choisissez une image JPEG, PNG ou WebP.", "manual");
  } else if (file && file.size > MAX_PHOTO_BYTES) {
    input.value = "";
    status("La photo dépasse 2 Mio.", "manual");
  } else if (file) {
    status("", "manual");
  }
  updateAttachment();
});
$("remove-photo").addEventListener("click", () => {
  $("photo").value = "";
  updateAttachment();
  $("attach-photo").focus();
});
$("question").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!busy && !event.repeat) $("ask-form").requestSubmit();
});

Promise.all([api("/healthz"), api("/api/me?optional=1").catch(() => null)]).then(([health, me]) => {
  pdfLimit = health.pdf_max_bytes || pdfLimit;
  if (!health.live_enabled) {
    $("mode").querySelector('option[value="live"]').disabled = true;
    $("mode").value = "replay";
  }
  showAccount(me);
}).catch(() => {
  $("login-error").textContent = "Le serveur MaintiDoc est indisponible.";
  $("login-error").hidden = false;
});
