"""Step 7: the Gradio interface.

Run from the project root:  python src/gradio_app.py     then open http://127.0.0.1:7860

It only shows what pipeline.py produces. Every text that comes from a document,
the model or a visitor goes through html.escape, so it cannot run code in the page.
"""
import html
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage statistics sent to anyone

import gradio as gr
import yaml

from generate import ROOT, Stop, detect_language
from pipeline import Pipeline, built_in_collection, load_models
from read_upload import UnreadableFile
from times import TimeLog
from uploads import UploadStore, index_upload

TEXT = {
    "en": {"search": "Searching the passages...", "write": "Reading the passages and writing. This can take a minute or two.",
           "check": "Checking each sentence against its passage...", "flag": "check this",
           "legend": "A marked sentence may not be supported by the passage it cites. The check is automatic and about "
                     "half of its warnings are wrong: read the passage.",
           "sources": "Passages given to the model", "stopped": "Stopped.", "licence": "Licence",
           "times": "Search {search} s, answer {answer} s, check {check} s.",
           "error": "Something went wrong. Please try again.", "gone": "This document is no longer here. Please add it again.",
           "length": "Please write a question of 3 to 500 characters."},
    "fr": {"search": "Recherche dans les passages...", "write": "Lecture des passages et rédaction. Cela peut prendre une à deux minutes.",
           "check": "Vérification de chaque phrase avec son passage...", "flag": "à vérifier",
           "legend": "Une phrase marquée n'est peut-être pas confirmée par le passage cité. La vérification est automatique et "
                     "environ la moitié des alertes sont fausses : lisez le passage.",
           "sources": "Passages donnés au modèle", "stopped": "Arrêté.", "licence": "Licence",
           "times": "Recherche {search} s, réponse {answer} s, vérification {check} s.",
           "error": "Un problème est survenu. Veuillez réessayer.", "gone": "Ce document n'est plus là. Veuillez l'ajouter de nouveau.",
           "length": "Veuillez écrire une question de 3 à 500 caractères."},
}
INTRO = """# Ask the theses · Interroger les thèses
Answers from ten open-licensed University of Ottawa theses and reports on AI, with their sources. Ask in English or French.
*Des réponses tirées de dix thèses et rapports sur l'IA de l'Université d'Ottawa, avec leurs sources. Questions en français ou en anglais.*"""
WARNING = """Answers are written by a small language model and can be wrong: open the passages to check.
*Les réponses sont écrites par un petit modèle de langue et peuvent être fausses : ouvrez les passages pour vérifier.*"""
BUILT_IN, UPLOADED = "The ten documents / Les dix documents", "My document / Mon document"
EXAMPLES = ["What exact match accuracy does TaRGET reach when repairing broken test cases?",
            "Comment LIME construit-il l'explication d'une prédiction ?",
            "What accuracy does GPT-5 reach on the Umple state machines?"]
CSS = """
.answer { font-size: 1.1rem; line-height: 1.6; }
.doubt { background: #fff1d9; color: #4a2900; border-bottom: 2px solid #8a4b00; }
.flag { color: #8a4b00; font-weight: 600; font-size: .85rem; white-space: nowrap; }
.dark .doubt { background: #3b2c12; color: #ffe3b3; } .dark .flag { color: #ffc46b; }
.source { border: 1px solid var(--border-color-primary); border-radius: 6px; padding: .6rem .9rem; margin: .5rem 0; overflow-wrap: anywhere; }
.source summary { cursor: pointer; }
.small { font-size: .9rem; opacity: .8; }
"""
e = html.escape


def link(text, url):
    return f'<a href="{e(url)}" target="_blank" rel="noopener">{e(text)}</a>' if url.startswith("https://") else e(text)


def answer_html(t, sentences, supported, note=""):
    """supported: {sentence number: True or False}, filled as the checks arrive."""
    lines = []
    for i, s in enumerate(sentences):
        doubtful = supported.get(i) is False
        text = f'<span class="doubt">{e(s["text"])}</span>' if doubtful else e(s["text"])
        cited = " ".join(f"[{n}]" for n in s["citations"])
        lines.append(f"<p>{text} {cited}" + (f' <span class="flag">{t["flag"]}</span>' if doubtful else "") + "</p>")
    legend = f'<p class="small">{t["legend"]}</p>' if False in supported.values() else ""
    return f'<div class="answer">{"".join(lines)}</div>{legend}<p class="small">{e(note)}</p>'


def sources_html(t, passages):
    blocks = []
    for i, p in enumerate(passages, start=1):
        one = p["page_start"] == p["page_end"]
        pages = f'page {p["page_start"]}' if one else f'pages {p["page_start"]}-{p["page_end"]}'  # same words in French
        credit = (f'<p class="small">{e(p["author"])}. {link(p["item_url"], p["item_url"])}. '
                  f'{t["licence"]}: {link(p["licence"], p["licence_url"])}</p>') if p["licence"] else ""
        blocks.append(f'<details class="source"><summary>[{i}] {e(p["title"])}, {pages}</summary>{credit}<p>{e(p["text"])}</p></details>')
    return f'<h3>{t["sources"]}</h3>{"".join(blocks)}'


def documents_text(collection):
    lines = [f'- {s["author"]}. [{s["title"]}]({s["item_url"]}). [{s["licence"]}]({s["licence_url"]})' for s in collection.sources.values()]
    return "\n".join([*lines, "", "Passages are text extracted from the PDFs and re-split; figures and tables are left out. "
                      "Parts that may belong to a publisher are not included."])


def create_demo(config, pipeline, built_in, log):
    s = config["app"]
    store = UploadStore(s["max_documents"], s["forget_after_minutes"])
    answers_in_progress = {}  # browser session -> generate.Stop

    def clean_up():
        while True:  # forget old uploads even when nobody uses the app
            time.sleep(60)
            store.forget_old()
    threading.Thread(target=clean_up, daemon=True).start()

    def ask(question, where, document, request: gr.Request):
        """Yields (answer, sources) each time the pipeline has something new."""
        question = question.strip()
        t = TEXT[detect_language(question)]
        if not 3 <= len(question) <= 500:
            yield answer_html(t, [], {}, t["length"]), ""
            return
        uploaded = where == UPLOADED
        collection = store.get(document["document_id"]) if uploaded and document else None if uploaded else built_in
        if collection is None:
            yield answer_html(t, [], {}, t["gone"]), ""
            return
        stop = answers_in_progress[request.session_hash] = Stop()
        source, sources, sentences, supported = "upload" if uploaded else "built-in", "", [], {}
        yield answer_html(t, [], {}, t["search"]), ""
        try:
            for event in pipeline.ask(question, collection, stop):
                if stop.stopped:
                    break
                if event["type"] == "passages":
                    sources = sources_html(t, event["passages"])
                    yield answer_html(t, [], {}, t["write"]), sources
                elif event["type"] == "text":
                    yield answer_html(t, [{"text": event["text"], "citations": []}], {}), sources
                elif event["type"] == "answer":
                    sentences = event["sentences"] or [{"text": event["message"], "citations": []}]
                    yield answer_html(t, sentences, {}, "" if event["refused"] else t["check"]), sources
                elif event["type"] == "check":
                    supported[event["sentence"]] = event["supported"]
                    yield answer_html(t, sentences, supported, t["check"]), sources
                elif event["type"] == "done":
                    log.write(source=source, **{k: event[k] for k in ("language", "refused", "sentences")}, **event["seconds"])
                    yield answer_html(t, sentences, supported, t["times"].format(**event["seconds"])), sources
        except Exception as error:
            if stop.stopped:  # the cut connection is not a failure
                yield answer_html(t, [], {}, t["stopped"]), sources
            else:
                log.write(source=source, error=type(error).__name__)
                yield answer_html(t, [], {}, t["error"]), sources
        else:
            if stop.stopped:
                yield answer_html(t, [], {}, t["stopped"]), sources
        finally:
            answers_in_progress.pop(request.session_hash, None)

    def stop_answer(request: gr.Request):
        """The Stop button, or the visitor closing the page."""
        if request.session_hash in answers_in_progress:
            answers_in_progress[request.session_hash].now()

    def forget(document):
        if document:
            store.delete(document["document_id"])

    def add(path, document):
        """Returns the document, the message, and where to search."""
        if path is None:
            return document, gr.skip(), gr.skip()
        path = Path(path)
        title, data = path.name[:120], path.read_bytes()
        path.unlink(missing_ok=True)  # Gradio wrote the file to disk to receive it: do not keep it
        forget(document)  # one document per visitor
        try:
            if len(data) > s["max_megabytes"] * 1024 * 1024:
                raise UnreadableFile(f"This file is larger than {s['max_megabytes']} MB.")
            if store.full():
                raise UnreadableFile("Too many documents are open. Please try again later.")
            document = index_upload(data, title, pipeline, store, config, log)
        except UnreadableFile as error:
            return None, str(error), gr.Radio(value=BUILT_IN)
        # The name is not repeated here: this text is shown as Markdown.
        return document, (f"Ready: {document['pages']} page(s), {document['passages']} passage(s). Your document is kept in memory "
                          f"only and forgotten after {s['forget_after_minutes']} minutes without a question."), gr.Radio(value=UPLOADED)

    def remove(document):
        forget(document)
        return None, "Your document has been forgotten. / Votre document a été oublié.", gr.Radio(value=BUILT_IN), None

    with gr.Blocks(title="Ask the theses", analytics_enabled=False, delete_cache=(600, 600)) as demo:
        document = gr.State(None, delete_callback=forget)
        gr.Markdown(INTRO)
        question = gr.Textbox(label="Your question / Votre question", lines=2, max_lines=5, max_length=500, submit_btn=False)
        where = gr.Radio([BUILT_IN, UPLOADED], value=BUILT_IN, label="Search in / Chercher dans")
        with gr.Row():
            send = gr.Button("Ask / Demander", variant="primary")
            halt = gr.Button("Stop / Arrêter")
        gr.Examples(EXAMPLES, question, label="Examples / Exemples")
        with gr.Accordion("Add your own document / Ajouter votre document", open=False):
            file = gr.File(label=f"PDF or text, up to {s['max_megabytes']} MB and {s['max_pages']} pages", file_types=[".pdf", ".txt", ".md"])
            message = gr.Markdown()
            drop = gr.Button("Forget my document / Oublier mon document", size="sm")
        result, passages = gr.HTML(), gr.HTML()
        gr.Markdown(WARNING)
        with gr.Accordion("Documents and licences / Documents et licences", open=False):
            gr.Markdown(documents_text(built_in))

        # The models use the whole processor: questions and uploads take turns, in one queue.
        one_at_a_time = {"concurrency_id": "models", "concurrency_limit": 1, "api_visibility": "private"}
        gr.on([send.click, question.submit], ask, [question, where, document], [result, passages], **one_at_a_time)
        file.upload(add, [file, document], [document, message, where], **one_at_a_time)
        halt.click(stop_answer, queue=False, api_visibility="private")
        drop.click(remove, document, [document, message, where, file], queue=False, api_visibility="private")
        demo.unload(stop_answer)
    return demo.queue(max_size=s["max_waiting"] + 1)


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    print("Loading the models (about a minute; much longer the first time)...", flush=True)
    pipeline = Pipeline(config, *load_models(config))
    demo = create_demo(config, pipeline, built_in_collection(config, pipeline.embedder), TimeLog(ROOT / config["app"]["time_log"]))
    try:
        # 127.0.0.1: only this computer can open the page.
        demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", "7860")), share=False, css=CSS,
                    max_file_size=f"{config['app']['max_megabytes']}mb",
                    # Nothing that records or shows what visitors did.
                    run_history=False, enable_monitoring=False, footer_links=["gradio"])
    finally:
        pipeline.writer.close()


if __name__ == "__main__":
    main()
