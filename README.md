# doc-to-action-agent

![CI](https://github.com/wenhuanliang/doc-to-action-agent/actions/workflows/ci.yml/badge.svg)

Turn messy business documents (supplier quotes, bills of quantities, invoices) into validated, structured data, and trigger follow-up actions automatically. Uncertain extractions go to a human instead of into your systems.

## How it works

1. **Extract**: a vision LLM copies the tables page by page; code maps the columns and returns a typed `Quote`.
2. **Validate**: business rules check the numbers (quantity × unit price, line sums vs. net total) and a confidence threshold.
3. **Act**: accepted documents trigger tools (create ticket, notify); the rest land in a review queue.
4. **Integrate**: use it from any MCP client, such as the Slack bot below, or from n8n through an authenticated webhook.

<!-- docs/architecture.png goes here -->

## Quickstart

```bash
cp .env.example .env        # add your API keys
docker compose up --build   # API on :8000, n8n on :5678
curl localhost:8000/health
```

The Docker setup is not tested yet. Inside the container, set `OLLAMA_BASE_URL` to an Ollama
the container can reach, such as `http://host.docker.internal:11434/v1`.

Local development:

```bash
pip install -e ".[dev]"
pytest
python -m doc_to_action.pipeline evals/samples/clean_digital.pdf   # PDF -> checks -> action
python -m doc_to_action.tools.check_integrations                   # test Slack and Jira keys
python -m doc_to_action.mcp_server                                 # MCP server over stdio
python -m doc_to_action.alice                                      # Slack bot that uses MCP
```

The default models run locally in [Ollama](https://ollama.com): `ollama pull qwen2.5:7b` and
`ollama pull qwen2.5vl:7b`. Without Slack and Jira keys in `.env`, messages and tickets are
written to `data/`.

## Alice (Slack bot over MCP)

Send Alice a quote as a PDF in a direct message and ask her to check or process it, or ask
which Jira tickets are open. A local model picks the tool, and every answer lists the tools
that were really called. Numbers that come from no tool are marked.

Alice does not import the pipeline or the Jira code. She gets her tools only from the MCP
servers listed in `alice_mcp.json`, so one more system is one more entry in that file:

| Server | Tools |
|---|---|
| `quotes` | `extract_quote`, `validate_quote`, `process_document` |
| `jira` | `list_tickets` (read-only) |

To run her:

1. Create a Slack app with Socket Mode, the bot event `message.im` and the bot scopes
   `chat:write`, `files:read` and `im:history`. Allow messages in the app's Messages tab.
2. Put the bot token and an app-level token (scope `connections:write`) into `.env` as
   `SLACK_BOT_TOKEN` and `SLACK_APP_TOKEN`.
3. Start Ollama, then run `python -m doc_to_action.alice`.

Known limit: processing the same PDF twice creates two tickets.

## n8n workflow

The API takes a PDF and works on it in the background, because a local model needs minutes:

| Endpoint | What it does |
|---|---|
| `POST /webhook/document` | Form upload with `file` (a PDF) and `mode` (`check`, the default, or `process`, which also lets the agent create the ticket and notify). Answers `202` with a job id. |
| `GET /jobs/{id}` | `queued`, `running`, `done` with the result, or `failed` with the reason |

Both need the header `X-API-Key` with the `API_KEY` from `.env`. The example value
`change-me` is refused. Jobs are kept in memory and run one after the other.

[`n8n/doc_to_action_workflow.json`](n8n/doc_to_action_workflow.json) uses it: a form to upload a
quote, then the API in `check` mode, a status check every 30 seconds, and a Slack message when
the quote needs a person or could not be read.

1. Start the API: `python -m uvicorn doc_to_action.api:app --port 8000`
2. Start n8n, for example with `npx n8n` (Node.js 24; in Windows PowerShell `npx.cmd n8n`), and
   open http://localhost:5678
3. Import the workflow file. Create a *Header Auth* credential with the name `X-API-Key` and your
   `API_KEY` as the value, and select it in both HTTP nodes.
4. Paste your Slack webhook URL into the node *Tell Slack*, publish the workflow and open the
   form URL from the node *Upload a quote*.

Tested with n8n 2.50 on Windows: a clean quote ends in *Accepted*, a messy one in *Tell Slack*.
n8n reaches the API at `127.0.0.1`, because `localhost` can resolve to IPv6, where uvicorn does
not listen. With `docker compose`, use `http://api:8000` instead.

## Tracing with Langfuse

Optional. Install the extra with `pip install -e ".[observability]"` and put the keys of a
[Langfuse](https://langfuse.com) project into `.env` as `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` (`LANGFUSE_HOST` defaults to the EU cloud). Without keys, nothing is
sent.

Each processed document becomes one trace with the model calls, the tool calls and their
arguments, and the document number, status, confidence and actions as metadata. Each question
to Alice is a trace too, grouped per Slack chat as a session. Page images are left out, but
the extracted text is sent, so use it only with documents that may leave your computer.

## Evaluation

<!-- TODO: results table (field-level accuracy, OCR vs. vision LLM) -->

## Handling failure cases

<!-- What breaks (low-quality scans, merged cells, missing totals) and how the pipeline reacts -->

## Roadmap

- [x] Vision-LLM extraction for scanned documents
- [x] MCP server
- [x] Slack bot that works through MCP
- [x] Webhook and n8n workflow template
- [x] Langfuse tracing
- [ ] Eval dashboard

## License

MIT
