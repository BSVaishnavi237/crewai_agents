# CrewAI Agents API

FastAPI backend exposing 10 CrewAI projects (Gemini via `gemini/gemini-3.5-flash-lite`).
Every route is `POST /agentN` with JSON body `{"input": "<text>"}` and returns `{"output": "<text>"}`.
`GET /` is a health check.

## Projects and input formats

| Route | Project | Input (`input` field) | Output |
|---|---|---|---|
| `/agent1` | Blog post crew (researcher, writer, editor; sequential) | Blog topic | Final blog (Markdown) |
| `/agent2` | Competitor analysis (hierarchical, scraping + news + SWOT) | Up to 3 URLs separated by commas, spaces or newlines. Empty or missing slots default to amazon.in, flipkart.com, meesho.com | Report (Markdown) |
| `/agent3` | Meeting notes (3 parallel tasks, then formatter) | Meeting transcript text | Notes (Markdown) |
| `/agent4` | Data report (pandas stats + 3 agents) | CSV file contents as text. Empty input uses demo sales data | Report (Markdown) |
| `/agent5` | Customer support flow (router: billing / account_access / other) | Customer message | Ticket report (Markdown) |
| `/agent6` | Resume screening flow (score >= 7 shortlist, else rejection email) | Job description, then one or more resumes, each preceded by a line `=== RESUME: name.txt ===` | `results.csv` content |
| `/agent7` | Bug triage flow (router: bug / feature / question) | `TITLE: ...`, `DESCRIPTION: ...`, optional `DOCUMENTATION: ...` (values may span lines). Without labels: first line is the title, the rest the description | Triage report (Markdown) |
| `/agent8` | Content repurposing flow (LinkedIn, Twitter/X, newsletter) | Article text (min 100 chars) | Content pack (Markdown) |
| `/agent9` | Lead qualification flow (router: score >= 7 qualified) | Lines `Lead Name:`, `Company:`, `Interest:`, `Budget:`, `Timeline:`, `Requirement:` | Report (Markdown) |
| `/agent10` | Approval report flow (review, decision, router) | Report text (min 30 chars) | Approval or revision report (Markdown) |

Invalid input returns HTTP 422 and runtime failures HTTP 500, both as `{"output": "Error: ..."}`.

## Run locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # GOOGLE_API_KEY also works
uvicorn app:app --host 0.0.0.0 --port 8000
```

Optional env vars: `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `MAX_CONCURRENT_RUNS` (default 3).

## Test (Postman or curl)

```bash
curl -X POST http://localhost:8000/agent5 \
  -H "Content-Type: application/json" \
  -d '{"input": "I was charged twice for my subscription"}'
```

Postman: method POST, Body > raw > JSON, `{"input": "hello"}`.

## Deploy

Use a host that runs `uvicorn app:app --host 0.0.0.0 --port $PORT` (Render, Railway, etc.), set `GEMINI_API_KEY` as an environment variable, and submit the backend base URL.
Runs take 30-120 s (agent2 and agent8 are the slowest), so choose a plan whose request timeout allows that.
