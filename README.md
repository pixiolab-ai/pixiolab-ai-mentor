# Pixiolab AI Mentor: companion code

[![tests](https://github.com/pixiolab-ai/pixiolab-ai-mentor/actions/workflows/tests.yml/badge.svg)](https://github.com/pixiolab-ai/pixiolab-ai-mentor/actions/workflows/tests.yml)

Runnable, tested code for the **Pixiolab AI Mentor** series: ten guides by Pixiolab for software engineers moving into AI engineering. The guides teach the ideas and print the important code; this repository holds that code in full, with tests, so you can run it, break it and watch how each system works.

Every folder is a small, self-contained project with its own README. Each README explains which chapters it accompanies, how the system is put together, how one request flows through the code, why it is built that way, and how to run and test it.

## The series

| No | Guide | What it covers |
|---|---|---|
| 00 | [The 45-Day AI Engineer Roadmap](https://pixiolab.com/guides/roadmap) | Start here. The whole course: what you build, what you learn each day, and how to begin. |
| 01 | [RAG, Explained](https://pixiolab.com/guides/rag) | Retrieval-augmented generation from first principles to production. |
| 02 | [Agentic Design Patterns](https://pixiolab.com/guides/agents) | How to design, build, evaluate and deploy agents. |
| 03 | [Evaluation Field Guide](https://pixiolab.com/guides/evaluation) | Proving AI systems work, and keeping them working. |
| 04 | [Production AI Features](https://pixiolab.com/guides/production) | Six features that turn a demo into a product, with full code. |
| 05 | [AI Engineering Projects](https://pixiolab.com/guides/projects) | 17 projects to build yourself, each with the tools, the data, the steps and the difficult parts of the code. |
| 06 | [System Design Interviews](https://pixiolab.com/guides/system-design) | How to lead the interview, six classic designs, four AI designs, and 32 practice prompts. |
| 07 | [AI Engineering Interview Q&A](https://pixiolab.com/guides/interview-qa) | 88 questions with answers you can say aloud, and what they usually ask next. |
| 08 | [When You Don't Know the Answer](https://pixiolab.com/guides/dont-know) | What to say when they ask about something you've never done: one answer with five steps. |
| 09 | [Get the Offer](https://pixiolab.com/guides/get-the-offer) | The job search for AI engineers: the right jobs, your resume, messages, interviews and offers. |

The guides are PDFs distributed by Pixiolab. They are not part of this repository.

## Guide to folder

| Guide | Folder | What's inside | Tests |
|---|---|---|---|
| 01 · RAG, Explained | [`guide-01-rag/`](guide-01-rag/) | A minimal RAG pipeline: chunking, embeddings, BM25 plus vector search, reciprocal rank fusion, reranking, cited generation; retrieval metrics and an eval runner | 24 |
| 02 · Agentic Design Patterns | [`guide-02-agents/`](guide-02-agents/) | Pattern skeletons: the tool-use loop, a tool registry, planning, reflection, routing, multi-agent, budgets, checkpoints, an MCP server, trajectory checks | 54 |
| 03 · Evaluation Field Guide | [`guide-03-evaluation/`](guide-03-evaluation/) | A tiny eval harness, an LLM judge, judge calibration (TPR/TNR, kappa), paired statistics, retrieval and agent metrics, a ship gate | 43 |
| 04 · Production AI Features | [`guide-04-production/`](guide-04-production/) | The full production app: retries and fallback, cost tracking, prompt regression tests, scheduled jobs, a request queue, permission-aware RAG; Docker Compose | 88 |
| 05 · AI Engineering Projects | [`guide-05-projects/`](guide-05-projects/) | The 14 printed programs, one for the difficult part of a project: comparing two searches, a gate for prompt changes, a cache key, a circuit breaker, an SQL check and more | 37 |
| 07 · AI Engineering Interview Q&A | [`guide-07-coding-round/`](guide-07-coding-round/) | The eight coding-round solutions from Module 09 | 38 |

Guides 00, 06, 08 and 09 have no folder. Guide 00 describes the 45-day course, and Guides 06, 08 and 09 are about interviews and the job search, not code. The folder of Guide 05 only has the short programs that the guide prints. The projects themselves are yours to build, and the exercises in the other folders point to the ones that grow out of them.

**Doing the 45-day course?** Don't start here. On [Day 1](https://pixiolab.com/path/d01), you make your own project from the [sourcebook-starter](https://github.com/pixiolab-ai/sourcebook-starter) template. Come here when you read a guide and want to run its code.

## Five-minute quickstart

You need Python 3.11 or later and Git. No API key is needed for this part.

```bash
git clone https://github.com/pixiolab-ai/pixiolab-ai-mentor.git
cd pixiolab-ai-mentor/guide-02-agents
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest                     # 54 tests, all offline
python -m examples.planning_demo     # a plan fails, gets revised, and finishes
python -m examples.mcp_client        # an MCP client calls the orders server
```

Then add a key and run a real agent:

```bash
cp .env.example .env                 # put your ANTHROPIC_API_KEY in it
set -a; . ./.env; set +a
python -m examples.support_agent "Where is my order ORD-12345678?"
```

Every folder works the same way: `cd` into it, install `requirements.txt` to run the code (or `requirements-dev.txt` to run the tests), and run commands from inside the folder.

## Which folder goes with which week of the course

The course doesn't need this repository. If you want more detail on a week's topic, this is the guide and its folder:

| Week of the course | Read | Run |
|---|---|---|
| 1 and 2 · Language models, prompts and tools | Guide 07, the part about LLM fundamentals; Guide 04, Feature 01 for retries; Guide 02 for tool use | `guide-04-production`: `scripts/block_types.py`, `app/llm/`, `tests/test_llm_client.py` |
| 3 · RAG | Guide 01 | `guide-01-rag` |
| 4 · Agents | Guide 02 | `guide-02-agents` |
| 5 · Evaluation | Guide 03 | `guide-03-evaluation` |
| 6 · Safety | Guide 03 for safety tests, and Guide 04, Feature 06 for permissions | `guide-03-evaluation`, `guide-04-production` |
| After Day 45 · Interview prep | Guides 06, 07, 08 and 09 | `guide-07-coding-round` |

## Using this repository with the guides

- **The printed code is here, line for line.** Where a guide prints an excerpt or splits a file across several listings, the repository has the complete file. Blank lines between definitions can differ from the PDF.
- **Each folder README lists its differences from the PDF**, such as a file that the guide shows in two states as a feature grows, or a version pin changed so the code installs on Python 3.11.
- **Additions are labeled.** Examples, eval runners, sample data and tests that the guides don't print are marked as additions in the folder READMEs.

## Conventions

- **Python 3.11 or later.** CI runs every folder on Python 3.11 and 3.13.
- **Model IDs come from environment variables**, with current Anthropic IDs as defaults (for example `LLM_MODEL=claude-haiku-5-5`). Model IDs go stale: set them to current ones from your provider's documentation. Prices in the code are illustrative; copy real ones from your provider's pricing page.
- **No secrets in code.** Folders that call a model have a `.env.example` with placeholders. Copy it to `.env`, which Git ignores.
- **Tests mock the model APIs.** No test calls a model, so the suite runs without keys, in seconds, and for free. Each folder's README explains how its tests mock the APIs and how to run the code against the real ones.
- **Guide 04's database tests run against Postgres with pgvector.** Locally they are skipped unless you set `DATABASE_URL`; CI provides a Postgres service container.

## Repository layout

```text
pixiolab-ai-mentor/
├── README.md                  this file
├── LICENSE                    MIT
├── .github/workflows/tests.yml  runs every folder's tests with mocked model APIs
├── guide-01-rag/              rag.py, eval_retrieval.py, run_eval.py, search_tool.py, docs/
├── guide-02-agents/           agent/, servers/, evals/, tools/, examples/
├── guide-03-evaluation/       evals/, app/tickets.py
├── guide-04-production/       app/, db/, evals/, prompts/, ops/, scripts/, docker-compose.yml
├── guide-05-projects/         one file for each printed program, p01_search_test.py to p17_rollout.py
└── guide-07-coding-round/     retry.py, bucket.py, chunker.py, topk.py, rrf.py, toolstream.py, evalh.py, fanout.py
```

Each folder also has `tests/`, `requirements.txt`, `requirements-dev.txt` and its own README. The folders whose code calls a model also have an `.env.example`.

## Run every test

```bash
for d in guide-01-rag guide-02-agents guide-03-evaluation guide-04-production guide-05-projects guide-07-coding-round; do
  (cd "$d" && python -m pytest -q) || break
done
```

Use a separate virtual environment per folder, or one with every folder's `requirements-dev.txt` installed. Run each folder on its own: two folders have an `app` package, so one pytest run across the whole repository would mix them up.

## Reporting a problem

If the code here and a guide disagree, or something doesn't run as described, [open an issue](https://github.com/pixiolab-ai/pixiolab-ai-mentor/issues) with the guide number, the chapter and what you saw.

## License

MIT. Copyright (c) 2026 Pixiolab. See [LICENSE](LICENSE).
