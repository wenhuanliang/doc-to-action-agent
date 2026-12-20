# doc-to-action-agent

![CI](https://github.com/wenhuanliang/doc-to-action-agent/actions/workflows/ci.yml/badge.svg)

Turn messy business documents (supplier quotes, bills of quantities, invoices) into validated, structured data, and trigger follow-up actions automatically. Uncertain extractions go to a human instead of into your systems.

## How it works

1. **Extract**: OCR (PaddleOCR) and/or a vision LLM read the document; a Pydantic AI agent returns a typed `Quote`.
2. **Validate**: business rules check the numbers (quantity × unit price, line sums vs. net total) and a confidence threshold.
3. **Act**: accepted documents trigger tools (create ticket, notify); the rest land in a review queue.
4. **Integrate**: use it from any MCP client, or call the authenticated webhook from n8n.

<!-- docs/architecture.png goes here -->

## Quickstart

```bash
cp .env.example .env        # add your API keys
docker compose up --build   # API on :8000, n8n on :5678
curl localhost:8000/health
```

Local development:

```bash
pip install -e ".[dev]"
pytest
python -m doc_to_action.pipeline evals/samples/clean_digital.pdf   # PDF -> checks -> action
python -m doc_to_action.tools.check_integrations                   # test Slack and Jira keys
python -m doc_to_action.mcp_server                                 # MCP server over stdio
```

The default models run locally in [Ollama](https://ollama.com): `ollama pull qwen2.5:7b` and
`ollama pull qwen2.5vl:7b`. Without Slack and Jira keys in `.env`, messages and tickets are
written to `data/`.

## Evaluation

<!-- TODO: results table (field-level accuracy, OCR vs. vision LLM) -->

## Handling failure cases

<!-- What breaks (low-quality scans, merged cells, missing totals) and how the pipeline reacts -->

## Roadmap

- [x] Vision-LLM extraction for scanned documents
- [x] MCP server
- [ ] n8n workflow template
- [ ] Langfuse tracing and eval dashboard

## License

MIT
