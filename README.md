# Intelligent Web Information Retrieval Agent

An AI agent that takes a natural-language question, navigates websites, and returns **the specific value requested** together with the **page(s) it came from**. It runs on **AMD ROCm** inside a container, using a local vision-language model (Qwen2.5-VL-7B-Instruct) served in-process with `transformers`. Model weights and Chromium are baked into the image.

## Key ideas

- **Answer only from the page.** The model is told never to use outside knowledge. If the information is not on the pages visited, the agent returns an empty answer instead of guessing.
- **Verification gate.** An answer is accepted only if the model's evidence quote appears in the page text (ignoring quote style, punctuation and spacing) *and* contains the answer value. Anything else is discarded.
- **Resident server + thin client.** The model and browser load once at container start. Each question is a short client process, so per-question time is inference plus page fetches.
- **Cheap first, browser second.** Pages are fetched over plain HTTP. Chromium is used only when a page loaded fine but is nearly empty (JavaScript-rendered).
- **Works with or without a start URL.** With a URL the agent navigates from that page. Without one it proposes candidate sites and Wikipedia articles, then runs the same loop on each.

## Architecture

```
 question ──► app.py (thin client) ──unix socket──► server.py (resident)
                                                       │
                       URL given ──────────────────────┤
                       no URL ► discover(): model-proposed sites + Wikipedia search
                                                       │
                                  ┌────────────────────┴──────────────────────┐
                                  │ loop per page (max 6 steps, time-boxed)    │
                                  │ 1. fetch_html   HTTP; Chromium if page     │
                                  │                 loaded but is nearly empty │
                                  │ 2. parse        clean text, tables, links  │
                                  │ 3. select       page head + best chunks,   │
                                  │                 ranked links               │
                                  │ 4. Qwen2.5-VL   JSON: found/value/evidence │
                                  │                 /next_url                  │
                                  │ 5. verify       evidence on the page and   │
                                  │                 contains the value?        │
                                  │    yes → answer + citation                 │
                                  │    no  → follow next_url or abstain        │
                                  └────────────────────────────────────────────┘
                                                       │
                              /app/output/<find-id>_output.json
```

### Files

| File | Role |
|------|------|
| `app.py` | Thin client. Sends the question to the server, waits if the model is still loading, **always** writes the output JSON. |
| `server.py` | Resident process: loads the model and browser once, runs the agent loop, serves requests over `/tmp/agent.sock`. |
| `eval.py` | Scores the agent on a test file: answer match, citation check, abstention, timing. |
| `tests.json` | Test cases (URL mode, JS-rendered page, open mode, must-abstain cases). |
| `requirements.txt` | Extra Python deps. Excludes `torch`/`transformers` (they come from the ROCm base image). |
| `Dockerfile` | ROCm PyTorch base image, deps installed without replacing ROCm torch, Chromium and model weights baked in. |

## Usage

```bash
python3 /app/app.py --find-id <ID> --description "<question>" [--url <START_URL>]
```

Always writes `/app/output/<ID>_output.json` with exactly two fields:

```json
{"answer": "£51.77", "source_urls": ["https://books.toscrape.com"]}
```

If the answer is not found (or anything goes wrong):

```json
{"answer": "", "source_urls": []}
```

`app.py` also accepts `--query-id` / `--query` as aliases and ignores unknown arguments. If no server is running when it is called (for example the container was started with this command instead of the default `CMD`), it starts `server.py` itself and waits for the model to load. Timing knobs: `AGENT_STARTUP_WAIT` (default 150 s) and `AGENT_QUESTION_TIMEOUT` (default 45 s).

### Build and run

```bash
# model weights go in models/vlm (once, with network)
python3 -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-VL-7B-Instruct', local_dir='models/vlm')"

docker build -t web-agent .
docker run -d --name agent --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16G web-agent

docker exec agent head -n 6 /tmp/server.log        # wait for "ready"
docker exec agent python3 /app/app.py --find-id t1 --url https://books.toscrape.com \
  --description "What is the price of A Light in the Attic?"
docker exec agent cat /app/output/t1_output.json
```

Run the test set: `docker exec -w /app agent python3 eval.py tests.json`
Debug logs: start the server with `AGENT_DEBUG=1` (add `AGENT_DUMP=/tmp/ctx` to save each prompt).

## AMD ROCm usage

- Base image: `rocm/pytorch` ROCm image; all inference runs on the AMD GPU.
- Dependencies are installed so pip never replaces ROCm PyTorch. The build fails if `torch.__version__` does not contain `rocm`.
- At startup `server.py` logs the torch version and GPU availability.

Measured inside the container on an AMD Developer Cloud droplet:

```
$ docker exec agent head -n 1 /tmp/server.log
loading model from /models/vlm | torch 2.13.0+rocm10.0.0 | gpu True

$ docker exec agent python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
2.13.0+rocm10.0.0 True AMD Instinct MI300X VF

$ docker exec agent rocm-smi        (idle, after model load)
Device  Node  IDs              Temp   Power   Partitions         SCLK     MCLK    Perf  PwrCap  VRAM%  GPU%
0       1     0x74b5, 21947    43.0C  173.0W  NPS1, SPX, 0       2100Mhz  900Mhz  auto  750.0W  9%     0%
```

Model weights load in about 5 seconds (`Loading weights: 100% 729/729 [00:05]` in the server log).

## Evaluation

`tests.json` holds 12 cases: five on books.toscrape.com (price, a fact one click away, a count on a category page, two must-abstain), two on quotes.toscrape.com (static and JavaScript-rendered), and five open-mode questions with no URL (one must-abstain). Results inside the Docker container:

| Metric | Result |
|--------|--------|
| Fully correct (answer + citations) | 11 / 12 |
| Answerable questions, answer correct | 9 / 9 |
| Answerable questions, citations correct | 8 / 9 |
| Unanswerable questions, correctly abstained | 3 / 3 |
| Time per question | median 1.9 s, p95 12.6 s, max 12.6 s |

The one miss (`open-novel`) returns the right answer, *Jane Austen*, but cites a film article instead of the novel's own page.

**Caveat:** these cases were used while developing the agent, so the score is optimistic. It shows the pipeline works end to end, not how it performs on unseen sites. Startup time has not been measured separately.

## Design decisions

| Decision | Reason |
|----------|--------|
| Local 7B VLM in-process (no vLLM) | One self-contained container; no second service; the same weights can read screenshots later. |
| Evidence-quote verification | The main defence against hallucination when a wrong answer scores nothing. |
| Abstain on failed verification | The task rewards returning nothing over guessing. |
| Prompt asks for the *complete* value and a *short* quote | Early tests returned partial values ("Leonardo") that passed verification but were incomplete. |
| Normalized comparison (quote style, punctuation, spacing) | Real pages use curly quotes and non-breaking spaces; strict matching rejected correct answers. |
| Chromium only for loaded-but-empty pages | Retrying errors and timeouts in a browser wasted most of the time budget without helping. |
| Descriptive User-Agent for Wikipedia | A generic browser User-Agent was blocked; a descriptive one works. |
| Single-threaded server | Playwright's sync API and one GPU model are not thread-safe. |
| Model proposes *where to look*, never the answer | Open mode uses model knowledge only to choose pages; every answer still has to be verified on a fetched page. |

## Known limitations

- **Single-page citations.** Only the page that contained the answer is cited. Questions that combine facts from several pages are not tracked with a provenance chain.
- **No interaction.** The agent follows links but does not type into search boxes, submit forms, or click buttons.
- **No PDF or image handling in the loop** (`pdfplumber` is installed; Qwen2.5-VL can read images).
- **Open mode is best-effort.** It depends on the model naming useful sites and on Wikipedia being reachable. Many guessed deep URLs return 404 or block automated access, and Wikipedia can lag official sources for "latest/current" questions.
- **Blocked sites** (e.g. HTTP 403 to automated clients) are skipped.
- **Verification can reject a correct answer** when the model's quote does not contain the complete value.
- **Small test set.** 12 cases, mostly demo sites.

## Roadmap

1. Larger, more varied test set (tables, pagination, search boxes, PDFs, cookie banners, similar-looking values).
2. Multi-hop provenance: cite exactly the pages needed for the answer.
3. Search-box and form interaction via Playwright.
4. PDF extraction and screenshot reading with the VLM.
5. Answer normalization tuned on the test set; embedding-based chunk and link ranking.

## Troubleshooting

- **Empty answers for everything:** check `/tmp/server.log`; the model may still be loading or failed to load.
- **`HTTP-only mode` in the log:** Chromium could not start; JS-rendered sites will not work.
- **A question needs more time:** adjust `DEADLINE`, `OPEN_BUDGET`, `PER_CANDIDATE` and `CTX_CHARS` in `server.py`.