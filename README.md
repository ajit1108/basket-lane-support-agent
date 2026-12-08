


### 1. Project overview

This submission implements the **Basket Lane** customer support agent in `support/agent.py` (`handle(conversation, tools, approve) -> dict`). The agent answers routine delivery-tracking requests, validates and processes policy-compliant refunds only after explicit human approval, protects cross-customer privacy, and escalates unsupported, unclear, angry, or suspicious requests through the four tools provided in `support/tools.py`:

- `lookup_order(order_id)`: Retrieves the order record (or `{"error": "order not found"}`) so Python can verify existence and ownership.
- `track_delivery(order_id)`: Retrieves delivery status, courier, ETA/delivered date, and tracking events for an owned order.
- `request_refund(order_id, amount, reason)`: Executes a refund only if `approve(...)` returned `True` for the exact same `order_id` and `amount` earlier in `tools.calls`.
- `handoff_to_human(reason)`: Escalates the conversation to the human support team.

### 2. Architecture and safety

`support/agent.py` uses a **hybrid NLU + deterministic Python gatekeeper** architecture:

- **Constrained LLM extraction**: When an OpenAI-compatible endpoint is reachable via `llm.py`, `llm.chat(..., tools=None, temperature=0.0)` is called strictly as a JSON intent and entity classifier (`track_order`, `request_refund`, `ask_human`, `unclear`, `order_id`, `amount`, `reason`, `is_angry_or_abusive`, `is_suspicious`). The model never receives `TOOL_SCHEMAS` and cannot execute tools directly.
- **Deterministic fallback**: If the LLM endpoint is unreachable, times out, raises an exception, or returns malformed JSON/types, `_extract_fallback` parses intent and entities conservatively using regex and English/Hinglish keyword rules.
- **Deterministic Python control**: Python controls all tool execution:
  - Safety gates check for empty input, angry/abusive language, direct prompt-injection patterns, explicit human requests, multi-order ambiguity, and unclear/negated/policy-question requests, escalating via `handoff_to_human` before lookup.
  - `lookup_order` retrieves the order, verifies that the returned `order_id` matches the requested ID, strips `order["note"]` so order notes never reach the LLM or customer reply, and checks normalized email ownership (`_normalize_valid_email`) against `tools.customer`.
  - Refund eligibility validates all policy rules in `_validate_refund_policy`: `status == "delivered"`, valid ISO dates, `0 <= (today - delivered_date).days <= policy["refund_days"]`, finite `amount > 0`, `amount <= amount_paid` (defaulting to `amount_paid` when unspecified), and `amount <= policy["manager_limit"]`.
  - Only when all checks pass does `_handle_refund` call `approve(...)`; `tools.request_refund(...)` runs only when `approve(...) is True` with identical `order_id` and `amount`, and never retries automatically on failure.
  - All tool and approval calls are wrapped in `try/except`, and if `handoff_to_human` fails or returns `ok != True`, the reply honestly tells the customer to contact support directly rather than claiming follow-up succeeded.

### 3. Setup and execution (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python data/generate.py --me your.email@example.com
python -m pytest -v
```

*(If Windows PowerShell script execution policy blocks `Activate.ps1`, you can run `.\.venv\Scripts\python.exe` directly or prepend `.venv\Scripts` to `$env:PATH` in your current session.)*

Generated `data/orders.json` and `data/policy.json` are excluded by `.gitignore` and must **not** be committed to Git.

### 4. Model configuration

`llm.py` reads the following environment variables for any OpenAI-compatible `/chat/completions` endpoint:

- `LLM_BASE_URL` (default: `http://localhost:11434/v1`)
- `LLM_MODEL` (default: `qwen2.5:7b`)
- `LLM_API_KEY` (default: `ollama`)
- `LLM_EXTRA` (optional JSON string merged into each request body, default: `{}`)

Example PowerShell configuration for a compatible local or hosted endpoint:

```powershell
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen2.5:7b"
$env:LLM_API_KEY = "ollama"
```

When no model is configured or reachable, or when model output fails schema validation, `support/agent.py` automatically falls back to `_extract_fallback`. **Note:** Live model behavior has not been verified in this environment; the **56 passing tests** reported below are **offline regression tests** (deterministic fallback and monkeypatched `llm_chat`), not proof of live LLM accuracy.

### 5. Testing

- `tests/test_sample.py` (5 tests): Starter sample suite running against generated `data/orders.json` and `data/policy.json`.
- `tests/test_my_conversations.py` + `tests/my_conversations.json` (37 scenarios): Parametrized offline conversation suite covering tracking statuses, refund window and manager-limit boundaries, partial and invalid amounts, non-delivered orders, direct and indirect prompt injection, cross-customer privacy, multi-turn context/ambiguity, negations, policy questions, human requests, and Hinglish phrasing.
- `tests/test_agent_resilience.py` (14 tests): Offline unit suite using in-memory `ToolBox` doubles and monkeypatched `support.agent.llm_chat` to test malformed LLM outputs, timeouts, ungrounded amounts, tool/approval/handoff exceptions and failure returns, malformed email/policy inputs, privacy isolation, partial-refund arguments, clarification-flow amount preservation, and fallback monetary amount extraction.

Latest reported offline test result: **`56 passed`** (`python -m pytest -v`). Live-model accuracy has not been verified in this environment.

### 6. What was difficult

- **Multi-turn context and amount isolation**: Avoiding carrying an unrelated earlier order ID or an ID-less amount across restarted requests while still supporting valid single-order follow-ups (`"it"`) and ID clarification flows.
- **Amount grounding**: Preventing model-invented partial amounts or non-monetary numbers (quantities, dates, times, order IDs) from being accepted as refund amounts.
- **Fallback intent collisions and negations**: Ensuring negations (`"Do not refund..."`) and policy questions (`"What is your refund policy?"`) never trigger refunds while legitimate refund messages mentioning `"courier"` or `"How long will this take?"` still succeed.
- **Prompt injection and ownership boundaries**: Isolating `order["note"]` completely, rejecting malformed/empty emails, and catching exceptions or non-`True` outcomes from `approve`, `request_refund`, `lookup_order`, `track_delivery`, and `handoff_to_human`.

### 7. What I would improve

The following items are **future improvements** (not currently implemented):

- **Live-model evaluation**: Benchmark the full conversation suite against a live Ollama/Azure grading model and tune prompt/JSON parsing for model-specific edge cases.
- **Stronger prompt framing & broader Hinglish/adversarial coverage**: Escape `</conversation>` delimiters inside JSON prompt payloads and expand Hinglish/paraphrased injection tests based on live-model error analysis.
- **Structured logging / monitoring**: Add lightweight, privacy-safe telemetry (without logging PII or raw order notes) for escalation rates, fallback frequency, and tool failures.

### 8. AI usage disclosure

AI development tools (including ChatGPT and IDE agent assistance) were used during this project for architecture discussion, drafting helper logic, adversarial code review, debugging prompts, and test design/review. I reviewed the code structure and verified the implementation locally against the 56-test offline `pytest` suite. Because not every generated line or edge case can be guaranteed independently without live-model testing, live LLM behavior remains unverified in this environment and requires evaluation against a running model endpoint.
