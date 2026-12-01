"""
Resident server. Started once by the container CMD:  python3 /app/server.py
Loads the model + browser once, then answers one question at a time over a unix socket.
Request : {"url": "...", "query": "..."}\n
Response: {"answer": "...", "citations": [...], "confidence": 0.9}\n
"""
import json, os, re, socketserver, time, unicodedata

with open("/tmp/agent.pid", "w") as _f:   # lets app.py tell "still loading" from "not running"
    _f.write(str(os.getpid()))
from urllib.parse import quote, urljoin, urlparse

import httpx
import torch
from bs4 import BeautifulSoup
from transformers import AutoModelForImageTextToText, AutoProcessor

SOCK = "/tmp/agent.sock"
MODEL_DIR = os.environ.get("MC3_MODEL_DIR", "/models/vlm")
DEBUG = os.environ.get("AGENT_DEBUG") == "1"
DUMP = os.environ.get("AGENT_DUMP")  # directory: save each prompt sent to the model
if DUMP:
    os.makedirs(DUMP, exist_ok=True)
MAX_STEPS = 6
DEADLINE = 24          # seconds per question (hard limit is 30)
CTX_CHARS = 5000       # page text sent to the model per step
OPEN_BUDGET = 25       # total seconds when no URL is given (discovery + candidates)
PER_CANDIDATE = 9      # max seconds spent on one candidate start page
MAX_CANDIDATES = 4      # from the model
MAX_TOTAL = 6           # after merging with Wikipedia hits

EMPTY = {"answer": "", "citations": []}

SYSTEM = (
    "You extract answers from web pages. Answer ONLY from the page text shown; never use "
    "outside knowledge.\n"
    "- 'value': the COMPLETE answer exactly as the page writes it, never a sentence: full names "
    "('Leonardo da Vinci', not 'Leonardo'), prices with their currency symbol ('$49.99'), "
    "counts as the bare number ('11').\n"
    "- 'evidence': the SHORTEST exact quote copied from the page text (one sentence or less, "
    "under 200 characters) that contains the complete value. Do not paraphrase.\n"
    "- If the page does not contain the answer, set found=false and pick the most promising "
    "'next_url' from the link list (empty string if none).\n"
    'Reply with ONLY a JSON object: {"found": bool, "value": str, "evidence": str, "next_url": str}'
)

# ---------------------------------------------------------------- model
print("loading model from", MODEL_DIR, "| torch", torch.__version__, "| gpu", torch.cuda.is_available(), flush=True)
processor = AutoProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda"
).eval()


def generate(system, user, max_new_tokens=300):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": user}]},
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def llm_json(system, user):
    """Ask for JSON, parse it, retry once on failure."""
    for _ in range(2):
        raw = generate(system, user)
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return {
                    "found": bool(d.get("found")),
                    "value": str(d.get("value", "")),
                    "evidence": str(d.get("evidence", "")),
                    "next_url": str(d.get("next_url", "")),
                }
            except Exception:
                pass
    return None


# ---------------------------------------------------------------- browser (optional)
BROWSER = None
try:
    from playwright.sync_api import sync_playwright
    _pw = sync_playwright().start()
    BROWSER = _pw.chromium.launch(headless=True)
    print("chromium ready", flush=True)
except Exception as e:
    print("chromium unavailable, HTTP-only mode:", e, flush=True)


WIKI_UA = "web-retrieval-agent/0.1 (https://github.com/reemHasan/AMD-MC4-Agent-Web-retrieval)"


def fetch_html(url, max_seconds=12):
    """Plain HTTP first. Chromium only for pages that loaded fine but are nearly empty
    (JS-rendered). HTTP errors, DNS failures and timeouts return "" immediately."""
    t0 = time.time()
    ua = WIKI_UA if urlparse(url).netloc.endswith("wikipedia.org") else "Mozilla/5.0"
    try:
        r = httpx.get(url, timeout=min(5, max_seconds), follow_redirects=True, headers={"User-Agent": ua})
    except Exception as e:
        if DEBUG:
            print(f"[fetch] {url} httpx failed: {e}", flush=True)
        return ""
    if DEBUG:
        print(f"[fetch] {url} status={r.status_code} len={len(r.text)}", flush=True)
    if r.status_code >= 400:
        return ""
    html = r.text
    thin = len(BeautifulSoup(html, "html.parser").get_text(" ", strip=True)) <= 400
    left = max_seconds - (time.time() - t0)
    if not thin or BROWSER is None or left < 3:
        return html
    try:  # JS-heavy page: render it
        page = BROWSER.new_page()
        try:
            page.goto(url, timeout=int(min(8, left) * 1000), wait_until="domcontentloaded")
            try:
                page.wait_for_load_state("networkidle", timeout=3000)
            except Exception:
                pass
            return page.content()
        finally:
            page.close()
    except Exception as e:
        if DEBUG:
            print(f"[fetch] {url} chromium failed: {e}", flush=True)
        return html


def parse(url, html):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "svg", "footer"]):
        t.decompose()
    for a in soup.find_all("a", title=True):  # visible text is often truncated; title has the full text
        a.string = a["title"]
    for tr in soup.find_all("tr"):  # keep table rows readable
        tr.append(" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])) + "\n")
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    links, seen = [], set()
    for a in soup.find_all("a", href=True):
        u = urljoin(url, a["href"]).split("#")[0]
        if urlparse(u).netloc == urlparse(url).netloc and u not in seen and u.startswith("http"):
            seen.add(u)
            links.append((a.get_text(" ", strip=True)[:60], u))
    return text, links


# ---------------------------------------------------------------- helpers
_PUNCT = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
                        "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def norm(s):
    s = unicodedata.normalize("NFKC", s).translate(_PUNCT)
    return re.sub(r"\s+", " ", s).strip().lower()


def loose(s):
    """Letters and digits only: ignores quotes style, dashes, spacing, punctuation."""
    return re.sub(r"[\W_]+", "", norm(s))


def verified(out, text):
    """The evidence must really be on the page, and must contain the answer value."""
    ev, val = out["evidence"], out["value"]
    if not out["found"] or not val.strip() or len(loose(ev)) < 3:
        return False
    if loose(ev) not in loose(text):
        return False
    return norm(val) in norm(ev) or loose(val) in loose(ev)


def tokens(s):
    return set(re.findall(r"\w{3,}", s.lower()))


def select_context(text, query, limit=CTX_CHARS, size=700, head=1200):
    """Always keep the start of the page (title, author, headline facts), then the chunks of
    the rest that best overlap the query, in original order."""
    if len(text) <= limit:
        return text
    top, rest = text[:head], text[head:]
    chunks = [rest[i:i + size] for i in range(0, len(rest), size)]
    q = tokens(query)
    ranked = sorted(range(len(chunks)), key=lambda i: -len(q & tokens(chunks[i])))
    keep, total = [], len(top)
    for i in ranked:
        if total + len(chunks[i]) > limit:
            break
        keep.append(i)
        total += len(chunks[i])
    return " ... ".join([top] + [chunks[i] for i in sorted(keep)])


def rank_links(links, query, k=40):
    q = tokens(query)
    return sorted(links, key=lambda l: -len(q & tokens(l[0] + " " + l[1])))[:k]


# ---------------------------------------------------------------- agent
def answer(url, query, budget=DEADLINE):
    start, visited = time.time(), set()
    for _ in range(MAX_STEPS):
        if time.time() - start > budget or not url or url in visited:
            break
        visited.add(url)
        text, links = parse(url, fetch_html(url, max_seconds=max(3, budget - (time.time() - start))))
        if not text:
            if DEBUG:
                print(f"[step] empty text for {url}", flush=True)
            break
        link_list = "\n".join(f"- {t} -> {u}" for t, u in rank_links(links, query))
        user = f"Question: {query}\n\nPAGE URL: {url}\nPAGE TEXT:\n{select_context(text, query)}\n\nLINKS:\n{link_list}"
        if DUMP:
            with open(f"{DUMP}/ctx_{int(time.time() * 1000)}.txt", "w") as f:
                f.write(user)
        out = llm_json(SYSTEM, user)
        if DEBUG:
            print(f"[step] url={url} text_len={len(text)} out={out}", flush=True)
        if out is None:
            break
        # Verification gate: evidence must literally appear on the page and contain the value
        if verified(out, text):
            # TODO multi-hop: cite only pages that contributed a needed fact
            return {"answer": out["value"].strip(), "citations": [url], "confidence": 0.9}
        if out["found"]:
            break  # claimed an answer but it failed verification -> abstain
        url = urljoin(url, out["next_url"]) if out["next_url"] else ""
    return dict(EMPTY)


# ---------------------------------------------------------------- open mode (no URL given)
SITES_SYSTEM = (
    "You help locate information. Given a question, list up to 4 start URLs of official or "
    "authoritative websites most likely to contain the answer, most likely first (homepage or "
    "a relevant section URL), and give the key entity or topic to look up on Wikipedia, with no "
    "question words (for 'Who wrote Hamlet?' use 'Hamlet'). This only decides WHERE TO LOOK; "
    "do not answer the question.\n"
    'Reply with ONLY a JSON object: {"urls": ["https://..."], "search_terms": "..."}'
)


def clean_urls(urls):
    out, seen = [], set()
    for u in urls:
        if not isinstance(u, str):
            continue
        u = u.strip()
        if u and not u.startswith("http"):
            u = "https://" + u
        p = urlparse(u)
        if p.scheme in ("http", "https") and "." in p.netloc and u not in seen:
            seen.add(u)
            out.append(u)
    return out[:MAX_CANDIDATES]


def propose_sites(query):
    """Returns (candidate urls, wikipedia search terms). The model's knowledge only chooses
    where to look; every answer must still pass the page-evidence check."""
    for _ in range(2):
        raw = generate(SITES_SYSTEM, f"Question: {query}", max_new_tokens=160)
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                terms = d.get("search_terms")
                terms = terms.strip() if isinstance(terms, str) else ""
                return clean_urls(d.get("urls", [])), (terms or query)
            except Exception:
                pass
    return [], query


def wikipedia_candidates(query, n=2):
    """Top Wikipedia articles for the question."""
    try:
        r = httpx.get(
            "https://en.wikipedia.org/w/api.php", timeout=5,
            params={"action": "query", "list": "search", "srsearch": query,
                    "srlimit": n, "format": "json"},
            headers={"User-Agent": WIKI_UA},
        )
        if r.status_code != 200:
            raise RuntimeError(f"status {r.status_code}: {r.text[:120]!r}")
        titles = [x["title"] for x in r.json()["query"]["search"]][:n]
        return ["https://en.wikipedia.org/wiki/" + quote(t.replace(" ", "_")) for t in titles]
    except Exception as e:
        if DEBUG:
            print(f"[open] wikipedia search failed: {e}", flush=True)
        return []


def discover(query):
    """Candidate start pages, interleaved: model guess, Wikipedia hit, model guess, ...
    Add more routes (search engine, etc.) here."""
    model, terms = propose_sites(query)
    wiki = wikipedia_candidates(terms)
    if DEBUG:
        print(f"[open] wikipedia terms={terms!r}", flush=True)
    merged, seen = [], set()
    for i in range(max(len(model), len(wiki))):
        for lst in (model, wiki):
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                merged.append(lst[i])
    return merged[:MAX_TOTAL]


def answer_open(query):
    start = time.time()
    candidates = discover(query)
    if DEBUG:
        print(f"[open] candidates={candidates} after {time.time() - start:.1f}s", flush=True)
    for url in candidates:
        remaining = OPEN_BUDGET - (time.time() - start)
        if remaining < 3:
            break
        res = answer(url, query, budget=min(PER_CANDIDATE, remaining))
        if res["answer"]:
            return res
    return dict(EMPTY)


# ---------------------------------------------------------------- socket server
class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            req = json.loads(self.rfile.readline())
            url = (req.get("url") or "").strip()
            res = answer(url, req["query"]) if url else answer_open(req["query"])
        except Exception as e:
            print("error:", e, flush=True)
            res = dict(EMPTY)
        self.wfile.write((json.dumps(res) + "\n").encode())


if __name__ == "__main__":
    if os.path.exists(SOCK):
        os.remove(SOCK)
    with socketserver.UnixStreamServer(SOCK, Handler) as s:  # single-threaded on purpose
        print("ready", flush=True)
        s.serve_forever()