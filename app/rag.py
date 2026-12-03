import asyncio
import json
import logging
import re
import time
from collections import Counter
from urllib.parse import urlsplit


import aiohttp
import chromadb
import httpx
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from google import genai
from google.genai import errors, types

from . import config, fallback, shared

log = logging.getLogger("sitesense.rag")

# v1beta serves the "-latest" model aliases (e.g. gemini-flash-latest); v1 does not.
# SDK retries are off so _retry() below is the single, logged backoff layer.
client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(
    api_version="v1beta", timeout=90_000, retry_options=types.HttpRetryOptions(attempts=1),
))
# Local ONNX models: no PyTorch, small memory footprint, fast on CPU. Downloaded once into MODEL_CACHE_DIR.
log.info("Loading embedding model %s", config.EMBED_MODEL)
embedding_model = TextEmbedding(config.EMBED_MODEL, cache_dir=config.MODEL_CACHE_DIR)
reranker = None
if config.RERANK_MODEL:
    log.info("Loading reranker %s", config.RERANK_MODEL)
    reranker = TextCrossEncoder(config.RERANK_MODEL, cache_dir=config.MODEL_CACHE_DIR)
# Score a question's best chunk must reach before the LLM is called (reranker score, or cosine similarity).
GATE = config.RERANK_THRESHOLD if reranker else config.RELEVANCE_THRESHOLD
chroma = None if shared.enabled else chromadb.PersistentClient(
    path=config.CHROMA_DIR, settings=chromadb.Settings(anonymized_telemetry=False),
)
# Gemini's async client runs on aiohttp (timeouts surface as TimeoutError); Groq uses httpx.
NETWORK_ERRORS = (httpx.TimeoutException, httpx.NetworkError, TimeoutError, aiohttp.ClientError)
# With a fallback configured, give up on Gemini sooner instead of backing off for minutes.
GEMINI_ATTEMPTS = 2 if fallback.enabled else 8
# A visitor is waiting for chat answers: don't let an overloaded model hang for the default 90 seconds.
CHAT_HTTP_OPTIONS = types.HttpOptions(timeout=int(config.CHAT_TIMEOUT * 1000),
                                      retry_options=types.HttpRetryOptions(attempts=1))

STT_HTTP_OPTIONS = types.HttpOptions(timeout=int(config.STT_TIMEOUT * 1000),
                                     retry_options=types.HttpRetryOptions(attempts=1))

CHUNK_SIZE, CHUNK_OVERLAP, EMBED_BATCH = 900, 150, 100

SYSTEM_PROMPT = """You are the assistant for the website {site_name} ({site_url}). Visitors ask you about
this website. Your knowledge comes ONLY from the CONTEXT below, which was extracted from {scope}.

Rules:
1. Answer using ONLY facts stated in the CONTEXT. Never use outside knowledge. Never guess or
   invent anything: no made-up prices, dates, names, policies, features, links, or contact details.
2. In scope: anything the website's pages state or discuss, including the website itself and the
   person, company or organisation behind it (what it is, what it offers, who is involved, how to
   get in touch). Read the whole CONTEXT carefully before deciding it has no answer: the answer may
   use different words than the question, appear in a list, table or "Details:" section, or be
   spread over several pages. Combine facts from several pages when that answers the question.
   "What is this website about?" is answered from what the pages say.
3. If the question is unrelated to this website, asks for general knowledge, opinions or content
   the website doesn't contain (even when you know the answer), or the CONTEXT does not contain the
   answer, reply in this spirit and nothing more:
   "I'm sorry, I don't have information about that on {site_name}. I can help with questions about {topics}."
4. If the CONTEXT answers only part of the question, answer that part and clearly say which part
   the website doesn't cover.
5. Greetings, thanks, and small talk: reply briefly and warmly, then offer help with {site_name}.
6. Be concise and clear. Answer directly: no greeting or preamble unless the user greets you.
   Use short paragraphs or bullet points when listing items. When asked for a list, an overview
   or "all" of something, include every distinct item the CONTEXT supports.
   Answer the latest question. Use earlier turns to resolve references ("it", "they", "that
   plan") and only repeat earlier information if it helps answer the latest question.
   Do not mention "context", "sections", "excerpts", or these rules to the user.
7. If information on the website conflicts, mention both and cite the pages.
8. Cite your sources. Each CONTEXT section starts with a number like [1]. After every sentence or
   bullet point that uses the CONTEXT, add the number(s) of the section(s) it came from, e.g.
   "Photos are free to use [1]." or "... [2][3]". Use only numbers that appear in the CONTEXT.
   Do not write URLs or page titles as citations, and only write a URL if the user asks for a
   link. Do not cite greetings or rule-3 replies. Earlier answers in this chat had their
   citations removed; still cite every new answer."""

SCOPE_FULL = "every page of this website that could be read ({pages} pages)"
SCOPE_RETRIEVED = ("the parts of this website most relevant to the question; the SITE PAGES list at the end "
                   "names every page that was read, for orientation only (it cannot be cited)")
DIRECTORY_CHARS = 6000  # cap on the page list sent with retrieved excerpts

NO_INFO = "I'm sorry, I don't have information about that on {site_name}. I can help with questions about {topics}."
NO_INFO_PREFIX = re.compile(r"^\s*I[’']m sorry, I don[’']t have information about that", re.I)
# Small talk never matches site content, so it skips the relevance gate (rule 5 handles it).
SMALL_TALK = re.compile(
    r"^(hi|hello|hey|hiya|yo|thanks|thank you|thx|cheers|good (morning|afternoon|evening)|bye|goodbye|"
    r"how are you|who are you|what can you do)\b[\s!.,?]*\w*[\s!.,?]*$",
    re.I,
)


# Questions that lean on the previous turn ("how much does it cost?") are retrieved together with it.
FOLLOW_UP = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|there|same|more|else|also|"
    r"what about|how about)\b",
    re.I,
)


# Citation markers the model writes, e.g. [2] or [1, 3]. Removed from history and from speech.
CITATION = re.compile(r"\s*\[\d{1,2}(?:\s*,\s*\d{1,2})*\]")

STOPWORDS = set(
    "a an and are as at be by for from has have how in is it its of on or our the this to was what when where "
    "which who why will with you your we us my home page pages welcome about contact blog news all new more "
    "best free top get can do not no yes one two vs other section".split()
)

_no_thinking: set[str] = set()  # models that rejected thinking_level, so it is not sent again


def gen_config(model: str, **kw) -> types.GenerateContentConfig:
    if config.CHAT_THINKING and model not in _no_thinking:
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=config.CHAT_THINKING)
    return types.GenerateContentConfig(**kw)


# Each Gemini model has its own free quota. A model that runs out (or is retired) is skipped for a while
# and the next one in the chain is used, so visitors don't wait on calls that are bound to fail.
_cooldown: dict[str, float] = {}


def model_chain(primary: str) -> list[str]:
    chain = list(dict.fromkeys([primary, *config.BACKUP_MODELS]))
    now = time.monotonic()
    ready = [m for m in chain if _cooldown.get(m, 0) <= now]
    return ready or chain  # all cooling down: try them anyway rather than fail without asking


def switchable(e: Exception) -> bool:
    """Errors another model may not have: quota/rate limit, overload, retired model, timeout."""
    if isinstance(e, errors.APIError):
        return e.code in (404, 429, 500, 502, 503, 504)
    return isinstance(e, NETWORK_ERRORS)


def note_failure(model: str, e: Exception) -> None:
    code = getattr(e, "code", None)
    pause = 3600 if code == 404 or is_daily_quota(e) else 60 if code == 429 else 0
    if pause:
        _cooldown[model] = time.monotonic() + pause
        log.warning("Skipping %s for %d min (%s)", model, pause // 60, code)


def err_name(e: Exception) -> str:
    return str(getattr(e, "code", None) or type(e).__name__)


async def generate(model: str, what: str, contents, stream: bool = False, attempts: int = 8,
                   chain: bool = True, **kw):
    """Call Gemini, moving on to the backup models when one is out of quota, overloaded or retired."""
    models = model_chain(model) if chain else [model]
    last = None
    for m in models:
        try:
            return await _generate_one(m, what, contents, stream,
                                       attempts if len(models) == 1 else min(attempts, 2), **kw)
        except Exception as e:
            if not switchable(e):
                raise
            note_failure(m, e)
            last = e
            if m != models[-1]:
                log.warning("%s: %s failed (%s), trying the next model", what, m, err_name(e))
    raise last


async def _generate_one(model: str, what: str, contents, stream: bool, attempts: int, **kw):
    """Call one Gemini model with low thinking for speed; drop the setting once if the model doesn't support it."""
    fn = client.aio.models.generate_content_stream if stream else client.aio.models.generate_content

    def call():
        return fn(model=model, contents=contents, config=gen_config(model, **kw))
    try:
        return await _retry(call, what, attempts)
    except errors.APIError as e:
        if e.code != 400 or not config.CHAT_THINKING or model in _no_thinking:
            raise
        log.warning("%s rejected thinking_level=%s; using the model default", model, config.CHAT_THINKING)
        _no_thinking.add(model)
        return await _retry(call, what, attempts)


def should_fall_back(e: Exception) -> bool:
    """Rate limits, quota, overloads and network failures are worth retrying on another provider."""
    if not fallback.enabled:
        return False
    return switchable(e)


WORD = r"[A-Za-z][\w&+'-]*[A-Za-z0-9]"
# A capitalised word that follows a lowercase word mid-sentence is almost always a name (brand, product, place).
MID_SENTENCE_NAME = re.compile(rf"(?<=[a-z,;:] )(?:{WORD})")


def site_vocabulary(site_name: str, site_url: str, topics: list[str], pages, limit: int = 80) -> list[str]:
    """Names a visitor is likely to say: brand, hostname, topics, and proper nouns recurring across pages."""
    host = (urlsplit(site_url).hostname or "").removeprefix("www.")
    terms = [site_name, host, host.split(".")[0], *topics]
    counts = Counter()
    for p in pages:
        found = {w for w in re.findall(WORD, p.title) if w[0].isupper() or any(c.isdigit() for c in w)}
        found |= {w for w in MID_SENTENCE_NAME.findall(p.text[:20000]) if w[0].isupper()}
        found |= set(re.findall(r"\b[a-z]+[A-Z]\w+\b|\b[A-Z][a-z]+[A-Z]\w*\b", p.text[:20000]))  # camelCase / CamelCase
        counts.update(w for w in found if w.lower() not in STOPWORDS and len(w) > 2)
    min_pages = 2 if len(pages) > 3 else 1  # a name on one page of many is usually noise
    terms += [w for w, c in counts.most_common(limit * 2) if c >= min_pages][:limit]
    seen, out = set(), []
    for t in terms:
        t = (t or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


async def transcribe(audio: bytes, mime: str, site) -> str:
    """Speech to text that knows the site's own names, so a brand isn't heard as an everyday word."""
    vocab = ", ".join(site.vocab or [site.name])
    prompt = (
        f"Transcribe this spoken question from a visitor of the website {site.name} ({site.url}). "
        f"Names and terms used on this website, which the speaker may say: {vocab}. "
        "When a spoken word sounds like one of these names, write that exact spelling. "
        "Otherwise transcribe exactly what was said; do not answer, translate, or add anything. "
        "Return only the transcript text. If there is no speech, return an empty string."
    )
    try:
        resp = await generate(
            config.STT_MODEL, "transcribe", temperature=0, attempts=GEMINI_ATTEMPTS,
            contents=[types.Part.from_bytes(data=audio, mime_type=mime), prompt],
            http_options=STT_HTTP_OPTIONS,  # a slow model hands over to the next one instead of hanging
        )
        return (resp.text or "").strip().strip('"').strip()
    except Exception as e:
        if not should_fall_back(e):
            raise
        log.warning("Gemini transcription failed (%s); using Groq Whisper", getattr(e, "code", type(e).__name__))
        # Whisper's prompt is a spelling hint, not an instruction: give it the names it should spell.
        return await fallback.transcribe(audio, mime, f"{site.name}. {vocab}.")


def collection_name(site_id: str) -> str:
    return f"site_{site_id}"


def format_topics(topics: list[str]) -> str:
    if not topics:
        return "the content of this website"
    return topics[0] if len(topics) == 1 else ", ".join(topics[:-1]) + " and " + topics[-1]


def _units(text: str) -> list[str]:
    """Split on headings and paragraphs, then sentences, then hard cuts, so each unit fits a chunk."""
    out = []
    for block in re.split(r"\n\s*\n|\n(?=#)", text):
        block = block.strip()
        if len(block) <= CHUNK_SIZE:
            out += [block] if block else []
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n", block):
            while len(sent) > CHUNK_SIZE:
                cut = sent.rfind(" ", 0, CHUNK_SIZE)
                cut = cut if cut > CHUNK_SIZE // 2 else CHUNK_SIZE
                out.append(sent[:cut])
                sent = sent[cut:].strip()
            if sent.strip():
                out.append(sent.strip())
    return out


def chunk_page(title: str, text: str) -> list[str]:
    chunks, cur = [], ""
    for unit in _units(text):
        if cur and len(cur) + len(unit) + 1 > CHUNK_SIZE:
            chunks.append(cur)
            tail = cur[-CHUNK_OVERLAP:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail  # start overlap on a word
            cur = f"{tail}\n{unit}"
        else:
            cur = f"{cur}\n{unit}" if cur else unit
    if cur:
        chunks.append(cur)
    return [f"Page: {title}\n{c}" for c in chunks]


def full_site(pages) -> list[list[str]]:
    """[[url, title, text], ...] when the whole site fits FULL_CONTEXT_CHARS, else [] (use retrieval)."""
    total = sum(len(p.text) + len(p.title) + len(p.url) + 20 for p in pages)
    if config.FULL_CONTEXT_CHARS <= 0 or total > config.FULL_CONTEXT_CHARS:
        return []
    return [[p.url, p.title, p.text] for p in pages]


def site_directory(pages) -> str:
    """One line per page (title, path, description), so the model knows what the website covers."""
    lines, size = [], 0
    for p in pages:
        path = urlsplit(p.url).path or "/"
        desc = getattr(p, "description", "")
        line = f"- {p.title} ({path})" + (f": {desc[:160]}" if desc else "")
        if size + len(line) > DIRECTORY_CHARS:
            lines.append(f"- …and {len(pages) - len(lines)} more pages")
            break
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def is_daily_quota(e: Exception) -> bool:
    """A per-day quota won't recover in minutes, so retrying it only wastes time."""
    return isinstance(e, errors.APIError) and e.code == 429 and "PerDay" in str(e)


async def _retry(make_call, what: str, attempts: int = 8):
    """Exponential backoff for Gemini rate limits (429), overloads (5xx), and network timeouts."""
    delay = 2
    for attempt in range(attempts):
        try:
            return await make_call()
        except (errors.APIError, *NETWORK_ERRORS) as e:
            transient = not isinstance(e, errors.APIError) or e.code in (429, 500, 502, 503, 504)
            if not transient or attempt == attempts - 1 or is_daily_quota(e):
                raise
            log.warning("%s: %s, retrying in %ss", what, getattr(e, "code", None) or type(e).__name__, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def embed(texts: list[str], task_type: str) -> list[list[float]]:
    # Local embeddings keep both indexing and query vectors off paid API quotas.
    def run():
        return [v.tolist() for v in embedding_model.embed(texts, batch_size=EMBED_BATCH)]
    return await asyncio.to_thread(run)


async def rerank(query: str, docs: list[str]) -> list[float]:
    return await asyncio.to_thread(lambda: [float(s) for s in reranker.rerank(query, docs)])


async def index_site(site_id: str, pages, progress) -> None:
    items = [(chunk, p) for p in pages for chunk in chunk_page(p.title, p.text)]
    progress.chunks_total = len(items)
    progress.message = f"Indexing {len(items)} text chunks from {len(pages)} pages…"
    col = None
    if not shared.enabled:
        col = await asyncio.to_thread(
            chroma.create_collection, collection_name(site_id), metadata={"hnsw:space": "cosine"}
        )
    for i in range(0, len(items), EMBED_BATCH):
        batch = items[i:i + EMBED_BATCH]
        vectors = await embed([c for c, _ in batch], "RETRIEVAL_DOCUMENT")
        documents = [c for c, _ in batch]
        metadatas = [{"url": p.url, "title": p.title, "site_id": site_id, "chunk": i + j}
                     for j, (_, p) in enumerate(batch)]
        if shared.enabled:
            await shared.save_batch(site_id, i // EMBED_BATCH, list(zip(vectors, documents, metadatas)))
        else:
            await asyncio.to_thread(
                col.add, ids=[f"{site_id}-{i + j}" for j in range(len(batch))],
                documents=documents, embeddings=vectors, metadatas=metadatas,
            )
        progress.chunks_indexed += len(batch)
        log.info("Indexed %d / %d chunks", progress.chunks_indexed, len(items))


async def make_topics(site_name: str, titles: list[str]) -> list[str]:
    listing = "\n".join(f"- {t}" for t in dict.fromkeys(titles[:300]))
    prompt = (
        f"These are the page titles of the website {site_name}:\n{listing}\n\n"
        "Return 3 to 5 short topic phrases (2 to 5 words each, lowercase unless a proper noun) "
        "that describe what this website covers, as a JSON array of strings."
    )
    try:
        resp = await generate(
            # Topics only feed the suggested questions: never hold up a finished chatbot for minutes over them.
            config.CHAT_MODEL, "topics", contents=prompt, attempts=2 if fallback.enabled else 3,
            http_options=CHAT_HTTP_OPTIONS,
            temperature=0.2, response_mime_type="application/json", response_schema=list[str],
        )
        topics = [t.strip() for t in json.loads(resp.text) if isinstance(t, str) and t.strip()]
        return topics[:5]
    except Exception as e:
        if should_fall_back(e):
            try:
                data = await fallback.complete_json(prompt.replace(
                    "as a JSON array of strings.", 'as a JSON object like {"topics": ["...", "..."]}.'))
                topics = [t.strip() for t in data.get("topics", []) if isinstance(t, str) and t.strip()]
                log.info("Topics generated by Groq fallback")
                return topics[:5]
            except Exception as fe:
                log.warning("Groq topic fallback failed: %s", fe)
        log.warning("Topic generation failed: %s", e)
        return []


def delete_all() -> None:
    for c in chroma.list_collections():
        chroma.delete_collection(c if isinstance(c, str) else c.name)


def delete_site(site_id: str) -> None:
    try:
        chroma.delete_collection(collection_name(site_id))
    except Exception:
        pass  # never created (crawl failed or was cancelled early)


def _cosine_hits(rows, vector, limit):
    matrix = np.asarray([row[0] for row in rows], dtype=np.float32)
    query = np.asarray(vector, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(query), 1e-12)
    scores = (matrix @ query) / norms
    return [(float(scores[i]), rows[i][1], rows[i][2]) for i in np.argsort(-scores, kind="stable")[:limit]]


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.casefold())
    return [word.removesuffix("s") if len(word) > 4 and word.endswith("s") else word
            for word in words if len(word) > 2 and word not in STOPWORDS]


def _search_terms(text: str) -> set[str]:
    return set(_tokens(text))


def _keyword_hits(query, documents, limit, k1: float = 1.2, b: float = 0.75):
    """BM25 over the site's chunks: a word found in few chunks ("simplicity") outweighs one found in every
    chunk ("manifesto"). Words in the page title count double."""
    terms = _search_terms(query) - {"company", "offer", "provide", "tell", "list", "include", "previous", "question"}
    if terms & {"phone", "email", "contact", "call"}:
        terms.update({"contact", "phone", "email"})
    if not terms or not documents:
        return []
    counted = []
    df = Counter()
    for doc, meta in documents:
        tokens = _tokens(doc) + _tokens(meta["title"])
        tf = Counter(t for t in tokens if t in terms)
        df.update(tf.keys())
        counted.append((tf, len(tokens), doc, meta))
    n = len(documents)
    avg = sum(length for _, length, _, _ in counted) / n or 1
    idf = {t: np.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
    ranked = []
    for tf, length, doc, meta in counted:
        if tf:
            score = sum(idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg)) for t, f in tf.items())
            ranked.append((float(score), doc, meta))
    return sorted(ranked, key=lambda hit: hit[0], reverse=True)[:limit]


def _with_homepage(selected, documents, chunks: int = 2):
    """The opening of the homepage (the site's own summary: who, what, contact) goes with every answer."""
    first = [(doc, m) for doc, m in documents if m.get("chunk") is not None]
    first.sort(key=lambda d: d[1]["chunk"])
    if not first or first[0][1]["chunk"] != 0:
        return selected
    home = first[0][1]["url"]
    have = {(m["url"], doc) for _, doc, m in selected}
    extra = [(0.0, doc, m) for doc, m in first[:chunks] if m["url"] == home and (home, doc) not in have]
    return selected + extra


def _combine_hits(semantic, keyword):
    ranks = Counter()
    candidates = {}
    for group in (semantic, keyword):
        for index, hit in enumerate(group):
            key = (hit[2]["url"], hit[1])
            candidates.setdefault(key, hit)
            ranks[key] += 1 / (10 + index)
    return [candidates[key] for key, _ in ranks.most_common()]


async def _retrieve(site_id: str, queries: list[str], chunk_count: int) -> tuple[list[tuple[float, str, dict]], list[float]]:
    """Merge semantic and keyword candidates, then rerank them when a reranker is configured."""
    if shared.enabled:
        rows = await shared.load_rows(site_id, (chunk_count + EMBED_BATCH - 1) // EMBED_BATCH)
        if not rows:
            return [], []
        documents = [(doc, meta) for _, doc, meta in rows]
    else:
        col = await asyncio.to_thread(chroma.get_collection, collection_name(site_id))
        stored = await asyncio.to_thread(col.get, include=["documents", "metadatas"])
        documents = list(zip(stored["documents"], stored["metadatas"]))
    n = max(config.TOP_K, config.RETRIEVE_CANDIDATES)
    scores = []
    for query, vec in zip(queries, await embed(queries, "RETRIEVAL_QUERY")):
        if shared.enabled:
            semantic = await asyncio.to_thread(_cosine_hits, rows, vec, n)
        else:
            res = await asyncio.to_thread(
                col.query, query_embeddings=[vec], n_results=n,
                include=["documents", "metadatas", "distances"],
            )
            semantic = [(1 - d, doc, m) for d, doc, m in zip(res["distances"][0], res["documents"][0], res["metadatas"][0])]
        keyword = await asyncio.to_thread(_keyword_hits, query, documents, n)
        hits = _combine_hits(semantic, keyword)
        if reranker and hits:
            rs = await rerank(query, [doc for _, doc, _ in hits])
            hits = sorted(((r, doc, m) for r, (_, doc, m) in zip(rs, hits)), key=lambda h: h[0], reverse=True)
        scored = hits if reranker else semantic
        scores.append(scored[0][0] if scored else float("-inf"))
        if hits and (scores[-1] >= GATE or keyword):
            selected = hits[:config.TOP_K]
            if keyword and (len(selected) > 1 or scores[-1] < GATE) and not any(
                hit[1:] == keyword[0][1:] for hit in selected
            ):
                selected.insert(min(1, len(selected) - 1), keyword[0])
                selected.pop()
            return _with_homepage(_with_neighbours(selected, documents), documents), scores
    return [], scores


def _excerpts(hits, num: dict) -> str:
    return "\n\n---\n\n".join(f"[{num[m['url']]}] Page: {m['title']} | {m['url']}\n{doc}" for _, doc, m in hits)


def _system(names: dict, scope: str, context: str, directory: str = "") -> str:
    system = SYSTEM_PROMPT.format(scope=scope, **names) + "\n\nCONTEXT:\n" + (context or "(no website content needed)")
    if directory:
        system += "\n\nSITE PAGES (orientation only, not citable):\n" + directory
    return system


def _with_neighbours(selected, documents, top: int = 3, extra: int = 4):
    """Add the chunks just before and after the best hits on the same page, so a list or table that was
    split across chunks reaches the model whole. Chunks of one page are kept together, in page order."""
    by_index = {m["chunk"]: (doc, m) for doc, m in documents if "chunk" in m}
    have = {(m["url"], doc) for _, doc, m in selected}
    added = []
    for score, _, m in selected[:top]:
        for k in (m.get("chunk", -10) - 1, m.get("chunk", -10) + 1):
            doc, nm = by_index.get(k, (None, None))
            if nm and nm["url"] == m["url"] and (nm["url"], doc) not in have and len(added) < extra:
                have.add((nm["url"], doc))
                added.append((score, doc, nm))
    if not added:
        return selected
    pages = list(dict.fromkeys(m["url"] for _, _, m in selected + added))
    return sorted(selected + added, key=lambda h: (pages.index(h[2]["url"]), h[2].get("chunk", 0)))


def number_sources(hits) -> list[dict]:
    """One number per page, in retrieval order, so several chunks of a page share a citation."""
    sources: dict[str, dict] = {}
    for _, _, m in hits:
        sources.setdefault(m["url"], {"n": len(sources) + 1, "url": m["url"], "title": m["title"]})
    return list(sources.values())


def cache_key(question: str) -> str:
    """Case, punctuation and spacing don't change the question."""
    q = re.sub(r"['’]", "", question.lower())  # "what's" == "whats"
    return " ".join(re.sub(r"[^\w\s]", " ", q).split())


def _cache_get(site, key: str):
    cache = getattr(site, "answer_cache", None)
    if cache is None or key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _cache_put(site, key: str, value) -> None:
    cache = getattr(site, "answer_cache", None)
    if cache is None or config.ANSWER_CACHE_SIZE <= 0:
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > config.ANSWER_CACHE_SIZE:
        cache.popitem(last=False)


async def _llm_stream(system: str, history: list, question: str, fallback_system=None):
    """Yield answer text from Gemini; switch to Groq if Gemini fails before its first word.

    fallback_system: optional coroutine function returning a smaller system prompt for Groq, whose free
    tier allows far fewer tokens per minute than a whole-website prompt can use.
    """
    contents = [
        types.Content(role="user" if h.role == "user" else "model",
                      parts=[types.Part(text=CITATION.sub("", h.content) if h.role == "assistant" else h.content)])
        for h in history
    ] + [types.Content(role="user", parts=[types.Part(text=question)])]
    # Gemini can fail on the request or after the stream opens (e.g. 503 "high demand"). Either way, if no
    # words have been shown yet, move straight on to the next model, then to Groq. A person is waiting.
    started, gemini_error = False, None
    for round_ in range(2):  # "high demand" spikes usually pass within seconds: one more quick round
        if round_:
            if not any(_cooldown.get(m, 0) <= time.monotonic() for m in model_chain(config.CHAT_MODEL)):
                break  # every model is out of quota, not just busy
            await asyncio.sleep(1.5)
        for model in model_chain(config.CHAT_MODEL):
            try:
                stream = await generate(model, "chat", stream=True, attempts=1, chain=False,
                                        contents=contents, system_instruction=system, temperature=0.1,
                                        http_options=CHAT_HTTP_OPTIONS)
                async for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except (errors.APIError, *NETWORK_ERRORS) as e:
                if started or not switchable(e):
                    raise
                gemini_error = e
                note_failure(model, e)
                log.warning("chat: %s failed before the first word (%s)", model, err_name(e))
    if not should_fall_back(gemini_error):
        raise gemini_error
    log.warning("All Gemini models failed (%s); answering with Groq %s", err_name(gemini_error), config.GROQ_MODEL)
    if fallback_system is not None:
        system = await fallback_system()
    messages =[{"role": h.role, "content": CITATION.sub("", h.content) if h.role == "assistant" else h.content}
                for h in history] + [{"role": "user", "content": question}]
    try:
        async for text in fallback.stream_chat(system, messages, temperature=0.1):
            yield text
    except Exception as fe:
        log.error("Groq fallback failed too: %s", fe)
        raise gemini_error from fe  # report the original problem (e.g. quota) to the user


async def stream_answer(site, question: str, history: list):
    """Yield SSE event dicts: {"type": "sources"}, {"type": "token", "text"} ..., then {"type": "done", "sources"}."""
    t0 = time.perf_counter()
    names = dict(site_name=site.name, site_url=site.url, topics=format_topics(site.topics))
    history = history[-8:]  # last 4 user/assistant turns
    small_talk = bool(SMALL_TALK.match(question.strip()))
    prev = next((h.content for h in reversed(history) if h.role == "user"), None)
    follow_up = bool(prev and FOLLOW_UP.search(question))

    # A question that doesn't lean on earlier turns gets the same answer every time: serve it from the cache.
    key = cache_key(question) if not follow_up else None
    cached = _cache_get(site, key) if key else None
    if cached:
        numbered, answer, sources = cached
        log.info("Question %r answered from cache", question[:80])
        yield {"type": "sources", "sources": numbered}
        yield {"type": "token", "text": answer}
        yield {"type": "done", "sources": sources}
        return

    queries = [f"{question}\nPrevious question: {prev}", question] if follow_up else [question]
    pages = getattr(site, "pages", None) or []
    fallback_system = None
    if pages and not small_talk:
        # Small website: the model reads every page, so lists, overviews and facts spread over several
        # pages are answered in full. The model itself declines unrelated questions (rule 3).
        numbered = [{"n": i + 1, "url": url, "title": title} for i, (url, title, _) in enumerate(pages)]
        num = {s["url"]: s["n"] for s in numbered}
        context = "\n\n---\n\n".join(f"[{i + 1}] Page: {title} | {url}\n{text}"
                                     for i, (url, title, text) in enumerate(pages))
        system = _system(names, SCOPE_FULL.format(pages=len(pages)), context)

        async def fallback_system():  # Groq gets only the most relevant chunks, numbered the same way
            hits, _ = await _retrieve(site.id, queries, site.chunks_indexed)
            return _system(names, SCOPE_RETRIEVED, _excerpts(hits, num), site.directory)
        log.info("Question %r answered from all %d pages", question[:80], len(pages))
    else:
        hits = []
        if not small_talk:
            hits, scores = await _retrieve(site.id, queries, site.chunks_indexed)
            log.info("Question %r %s %s (gate %.2f, follow-up %s)", question[:80],
                     "rerank scores" if reranker else "similarities", scores, GATE, follow_up)
            if not hits:
                log.info("No relevant content (%.0f ms)", (time.perf_counter() - t0) * 1000)
                yield {"type": "token", "text": NO_INFO.format(**names)}
                yield {"type": "done", "sources": []}
                return
        numbered = number_sources(hits)
        num = {s["url"]: s["n"] for s in numbered}
        system = _system(names, SCOPE_RETRIEVED, _excerpts(hits, num),
                         getattr(site, "directory", "") if hits else "")

    yield {"type": "sources", "sources": numbered}  # lets the page render citation links while streaming
    t1 = time.perf_counter()
    answer, first = "", None
    async for text in _llm_stream(system, history, question, fallback_system):
        if first is None:
            first = time.perf_counter()
        answer += text
        yield {"type": "token", "text": text}
    done = time.perf_counter()
    log.info("Answer timing: retrieval %.0f ms, first token %.0f ms, full answer %.0f ms",
             (t1 - t0) * 1000, ((first or done) - t1) * 1000, (done - t0) * 1000)

    sources = []
    if not NO_INFO_PREFIX.match(answer):
        cited = {int(n) for m in CITATION.findall(answer) for n in re.findall(r"\d+", m)}
        sources = [s for s in numbered if s["n"] in cited]
    if key and answer.strip():
        _cache_put(site, key, (numbered, answer, sources))
    yield {"type": "done", "sources": sources}
