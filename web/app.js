// The page talks to the API in src/server.py. Text from documents and from the
// model is always added with textContent, never as HTML, so it cannot run code.
const TEXT = {
  en: {
    title: "Ask the theses", other: "Français",
    intro: "Answers from ten open-licensed University of Ottawa theses and reports on AI, with their sources. Ask in English or French.",
    searchIn: "Search in", builtIn: "The ten documents", add: "Add your own PDF or text", remove: "Forget my document",
    label: "Your question", send: "Ask", sources: "Passages given to the model",
    legend: "Marked sentences may not be supported by the passage they cite. The check is automatic and about half of its warnings are wrong: read the passage.",
    warning: "Answers are written by a small language model and can be wrong. Open the passages to check.",
    documents: "Documents and licences",
    changes: "Passages are text extracted from the PDFs and re-split; figures and tables are left out. Parts that may belong to a publisher are not included.",
    searching: "Searching the passages. Other questions may be ahead of yours.", writing: "Reading the passages and writing. This can take a minute or two.",
    checking: "Checking each sentence against its passage.", check: "check this", page: "page", pages: "pages",
    licence: "Licence", reading: "Reading your document. This can take a minute or two.",
    added: (d, l) => `“${d.title}” is ready (${d.passages} passage${d.passages > 1 ? "s" : ""}). It is kept in memory only and forgotten after ${l.forget_after_minutes} minutes without a question.`,
    limits: l => `Up to ${l.max_megabytes} MB and ${l.max_pages} pages.`,
    removed: "Your document has been forgotten.", lost: "The connection was lost. Please try again.",
    times: s => `Search ${s.search} s, answer ${s.answer} s, check ${s.check} s.`,
    examples: ["What exact match accuracy does TaRGET reach when repairing broken test cases?",
               "Comment LIME construit-il l'explication d'une prédiction ?",
               "What accuracy does GPT-5 reach on the Umple state machines?"],
  },
  fr: {
    title: "Interroger les thèses", other: "English",
    intro: "Des réponses tirées de dix thèses et rapports sur l'IA de l'Université d'Ottawa, sous licence ouverte, avec leurs sources. Posez vos questions en français ou en anglais.",
    searchIn: "Chercher dans", builtIn: "Les dix documents", add: "Ajouter un PDF ou un texte", remove: "Oublier mon document",
    label: "Votre question", send: "Demander", sources: "Passages donnés au modèle",
    legend: "Les phrases marquées ne sont peut-être pas confirmées par le passage cité. La vérification est automatique et environ la moitié des alertes sont fausses : lisez le passage.",
    warning: "Les réponses sont écrites par un petit modèle de langue et peuvent être fausses. Ouvrez les passages pour vérifier.",
    documents: "Documents et licences",
    changes: "Les passages sont du texte extrait des PDF puis redécoupé, sans les figures ni les tableaux. Les parties qui peuvent appartenir à un éditeur ne sont pas incluses.",
    searching: "Recherche dans les passages. D'autres questions passent peut-être avant la vôtre.", writing: "Lecture des passages et rédaction. Cela peut prendre une à deux minutes.",
    checking: "Vérification de chaque phrase avec son passage.", check: "à vérifier", page: "page", pages: "pages",
    licence: "Licence", reading: "Lecture de votre document. Cela peut prendre une à deux minutes.",
    added: (d, l) => `« ${d.title} » est prêt (${d.passages} passage${d.passages > 1 ? "s" : ""}). Il reste seulement en mémoire et sera oublié après ${l.forget_after_minutes} minutes sans question.`,
    limits: l => `Jusqu'à ${l.max_megabytes} Mo et ${l.max_pages} pages.`,
    removed: "Votre document a été oublié.", lost: "La connexion a été perdue. Veuillez réessayer.",
    times: s => `Recherche ${s.search} s, réponse ${s.answer} s, vérification ${s.check} s.`,
    examples: ["Comment LIME construit-il l'explication d'une prédiction ?",
               "Qu'est-ce que TransSHAP ?",
               "Quel score GPT-5 obtient-il sur les machines à états Umple ?"],
  },
};
const $ = id => document.getElementById(id);
let language = navigator.language.startsWith("fr") ? "fr" : "en";
let limits = null, upload = null, useUpload = false, busy = false;
const t = () => TEXT[language];

function element(tag, text, className) {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function link(text, url) {
  const a = element("a", text);
  if (/^https:\/\//.test(url)) { a.href = url; a.target = "_blank"; a.rel = "noopener"; }
  return a;
}

function showTexts() {
  document.documentElement.lang = language;
  document.title = t().title;
  for (const e of document.querySelectorAll("[data-t]")) e.textContent = t()[e.dataset.t];
  $("language").textContent = t().other;
  $("built-in").textContent = t().builtIn;
  if (limits && !upload) $("upload-note").textContent = t().limits(limits);
  $("examples").replaceChildren(...t().examples.map(q => {
    const b = element("button", q, "quiet");
    b.type = "button";
    b.onclick = () => { $("question").value = q; $("question").focus(); };
    return b;
  }));
}

function showChoice() {
  $("built-in").setAttribute("aria-pressed", String(!useUpload));
  $("uploaded").setAttribute("aria-pressed", String(useUpload));
  $("uploaded").hidden = $("remove").hidden = !upload;
  $("uploaded").textContent = upload ? upload.title : "";
  $("examples").hidden = useUpload;
}

function setBusy(value) {
  busy = value;
  for (const id of ["send", "file", "remove", "built-in", "uploaded"]) $(id).disabled = value;
}

function note(id, text, isError = false) {
  $(id).textContent = text;
  $(id).classList.toggle("error", isError);
}

async function errorText(response) {
  const body = await response.json().catch(() => ({}));
  return typeof body.detail === "string" ? body.detail : t().lost;
}

// --- Results -----------------------------------------------------------------

function showPassages(passages) {
  $("sources").replaceChildren(...passages.map((p, i) => {
    const d = element("details", "", "source");
    d.id = `source-${i + 1}`;
    const where = p.page_start === p.page_end ? `${t().page} ${p.page_start}` : `${t().pages} ${p.page_start}-${p.page_end}`;
    d.append(element("summary", `[${i + 1}] ${p.title}, ${where}`));
    if (p.licence) {
      const credit = element("p", "", "note");
      credit.append(`${p.author}. `, link(p.item_url, p.item_url), `. ${t().licence}: `, link(p.licence, p.licence_url));
      d.append(credit);
    }
    d.append(element("p", p.text));
    return d;
  }));
}

function showSentences(sentences) {
  $("answer").replaceChildren(...sentences.map((s, i) => {
    const p = element("p");
    p.id = `sentence-${i}`;
    p.append(element("span", s.text), " ");
    for (const n of s.citations) {
      const b = element("button", `[${n}]`, "cite");
      b.type = "button";
      b.onclick = () => {
        for (const d of document.querySelectorAll(".source")) d.classList.remove("shown");
        const d = $(`source-${n}`);
        d.open = true;
        d.classList.add("shown");
        d.scrollIntoView({ block: "nearest" });
      };
      p.append(b);
    }
    return p;
  }));
}

function show(event) {
  if (event.type === "passages") { showPassages(event.passages); $("sources-title").hidden = false; note("progress", t().writing); }
  if (event.type === "text") $("answer").replaceChildren(element("p", event.text));
  if (event.type === "answer") {
    if (event.refused) $("answer").replaceChildren(element("p", event.message));
    else { showSentences(event.sentences); note("progress", t().checking); }
  }
  if (event.type === "check" && !event.supported) {
    const p = $(`sentence-${event.sentence}`);
    p.firstChild.classList.add("doubt");
    p.append(" ", element("span", t().check, "flag"));
    $("legend").hidden = false;
  }
  if (event.type === "done") { note("progress", ""); note("times", t().times(event.seconds)); }
  if (event.type === "error") note("progress", event.message, true);
}

$("form").onsubmit = async e => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (busy || question.length < 3) return;
  setBusy(true);
  $("result").hidden = false;
  $("legend").hidden = $("sources-title").hidden = true;
  $("asked").textContent = question;
  $("answer").replaceChildren();
  $("sources").replaceChildren();
  note("times", "");
  note("progress", t().searching);
  let finished = false;
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, document_id: useUpload ? upload.document_id : null }),
    });
    if (!response.ok) { note("progress", await errorText(response), true); return; }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let waiting = "";
    for (;;) {  // one JSON object per line; a line can arrive in several pieces
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (waiting + value).split("\n");
      waiting = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        finished ||= event.type === "done" || event.type === "error";
        show(event);
      }
    }
    if (!finished) note("progress", t().lost, true);
  } catch {
    note("progress", t().lost, true);
  } finally {
    setBusy(false);
  }
};
$("question").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("form").requestSubmit(); }
};

// --- Uploads -----------------------------------------------------------------

async function forget() {
  if (upload) await fetch("/api/documents", { method: "DELETE", headers: { "X-Document-Id": upload.document_id } }).catch(() => {});
  upload = null;
  useUpload = false;
  showChoice();
}

$("file").onchange = async () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file || busy) return;
  setBusy(true);
  try {
    if (limits && file.size > limits.max_megabytes * 1024 * 1024) { note("upload-note", t().limits(limits), true); return; }
    note("upload-note", t().reading);
    const response = await fetch("/api/documents", {
      method: "POST", headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name.slice(0, 60)) }, body: file,
    });
    if (!response.ok) { note("upload-note", await errorText(response), true); return; }
    const added = await response.json();
    await forget();  // one document at a time
    upload = added;
    useUpload = true;
    showChoice();
    note("upload-note", t().added(upload, limits));
  } catch {
    note("upload-note", t().lost, true);
  } finally {
    setBusy(false);
  }
};
$("remove").onclick = async () => { await forget(); note("upload-note", t().removed); };
$("built-in").onclick = () => { useUpload = false; showChoice(); };
$("uploaded").onclick = () => { useUpload = true; showChoice(); };
$("language").onclick = () => { language = language === "en" ? "fr" : "en"; showTexts(); };

showTexts();
showChoice();
fetch("/api/status").then(r => r.json()).then(s => {
  limits = s.limits;
  showTexts();
  $("documents").replaceChildren(...s.documents.map(d => {
    const li = element("li");
    li.append(`${d.author}. `, link(d.title, d.item_url), ". ", link(d.licence, d.licence_url));
    return li;
  }));
}).catch(() => note("upload-note", t().lost, true));
