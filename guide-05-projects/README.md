# Guide 05 · AI Engineering Projects: the printed programs

The 14 short programs from *AI Engineering Projects* (Guide 05 of Pixiolab AI Mentor), with tests. Each one is the difficult part of a project. The rest of the project is yours to build, with the steps in the guide.

Take the file that you need, put it into your own project, and change it. If you copy code out of the PDF, the spaces at the start of each line are lost, and Python needs them. Here they're still there.

| Project | File | What it does |
|---|---|---|
| 1 · A test for your search | `p01_search_test.py` | Counts how many of the right passages a search has found (`recall_at_k`), and says whether a change is more than luck (`paired_bootstrap`). |
| 2 · A check for every prompt change | `p02_prompt_gate.py` | Compares the results before and after a change, case by case, and answers "pass", "warn" or "fail". |
| 3 · A cache for repeated questions | `p03_cache_key.py` | Makes the key for a stored answer. Two customers never share one, and neither do two versions of a prompt. |
| 4 · An assistant for internal documents | `p04_rank_fusion.py` | Puts the results of two searches together, by rank (`rrf`) or by score (`linear_fusion`). |
| 5 · One gateway for all model calls | `p05_circuit_breaker.py` | Stops sending requests to a provider that's down, and tries again with one request after 30 seconds. |
| 6 · Protect an agent | `p06_tool_rules.py` | Decides for every tool call: allow it, block it, or ask a person. The model has no say in it. |
| 7 · Questions to a database | `p07_read_only_role.sql` | A database user who can only read four tables. This is the real protection. |
| 7 · Questions to a database | `p07_sql_check.py` | Checks the SQL that a model has written before it runs, and adds a limit. |
| 8 · Data from invoices | `p08_find_value.py` | Finds the place on the page where a value stands. If there's no place, a person has to look. |
| 9 · A judge you can trust | `p09_judge_report.py` | Compares a judge's grades with yours, and works out how many answers are really good. |
| 10 · Docs that notice when the code changes | `p10_doc_changes.py` | Finds the commits in a Git project that changed code and docs together. |
| 14 · A knowledge graph | `p14_graph_query.py` | Runs a query that you wrote. The model only chooses which one, and the values. |
| 16 · Turn real mistakes into tests | `p16_spans.py` | Writes down what goes into each step of your app, what comes out, and how long it takes. |
| 17 · Release a new prompt step by step | `p17_rollout.py` | Puts each user into a group and keeps them there, and says whether the new version is at most a little worse. |

Projects 11, 12, 13 and 15 have no printed program.

## Run the tests

You need Python 3.11 or later. You don't need an API key, because no program here calls a model.

```bash
cd guide-05-projects
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

The tests are in `tests/test_programs.py`. They're a good place to see how a program is used, and to break one on purpose: change a number in `p05_circuit_breaker.py`, for example, and see which promise no longer holds.

`requirements.txt` says which project needs which package. If you only use one program, install only its package. Projects 1, 3, 4, 5, 6, 10 and 16 need nothing but Python, and Project 14 needs a Neo4j driver when you run it for real (`pip install neo4j`).

## Before you use them for real

- **Project 5** keeps its state in one process. If your gateway runs on several servers, keep the state in Redis.
- **Project 7** needs both parts. The SQL check finds mistakes and gives good error messages, and the database user makes sure that nothing can be changed even if the check misses something.
- **Project 16** stores everything in a list in memory, also personal data that your users type. Decide what may be stored before you connect it to a real app.

## Differences from the PDF

None: the programs are the ones that are printed. The names of the files and the tests are additions.
