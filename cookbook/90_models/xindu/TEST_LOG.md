# Xindu Tests

### basic.py

**Status:** SKIP (no live API key in CI/test environment)

**Description:** Basic Xindu model cookbook covering sync, streaming, async, and async streaming agent responses.

**Result:** Imported and pattern-checked locally; live API calls skipped because `XINDU_API_KEY` is not available in this test environment.

---

### tool_use.py

**Status:** SKIP (no live API key in CI/test environment)

**Description:** Agent with `WebSearchTools()` covering sync, streaming, async, and async streaming tool calls.

**Result:** Imported and pattern-checked locally; live API calls skipped because `XINDU_API_KEY` is not available in this test environment.

---

### structured_output.py

**Status:** SKIP (no live API key in CI/test environment)

**Description:** Agent with `output_schema=MovieScript` prompted with "New York".

**Result:** Imported and pattern-checked locally; live API calls skipped because `XINDU_API_KEY` is not available in this test environment.

---

### Unit tests

`libs/agno/tests/unit/models/test_xindu.py`: 10 passed, without network access.
