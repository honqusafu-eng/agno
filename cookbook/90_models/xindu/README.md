# Xindu Cookbook

This cookbook demonstrates how to use Xindu with the Agno framework. Xindu is an
OpenAI-compatible inference gateway (`https://xindu.xyz/v1`) serving frontier and open
models behind a single endpoint.

> **Prerequisites**: Fork and clone this repository if needed

## Quick Start

### 1. Create and activate a virtual environment

```shell
python3 -m venv ~/.venvs/aienv
source ~/.venvs/aienv/bin/activate
```

### 2. Export your `XINDU_API_KEY`

Get your API key from https://xindu.xyz (see https://xindu.xyz/docs for API documentation).

```shell
export XINDU_API_KEY=***
```

### 3. Install libraries

```shell
uv pip install -U openai ddgs agno
```

### 4. Run basic Agent

```shell
python cookbook/90_models/xindu/basic.py
```

### 5. Run Agent with Tools

```shell
python cookbook/90_models/xindu/tool_use.py
```

### 6. Run Agent that returns structured output

```shell
python cookbook/90_models/xindu/structured_output.py
```

## Model Ids

The examples use `gpt-5.4-mini` (the default `Xindu` model id), which supports streaming,
tool calling, and structured outputs. Query `GET /v1/models` against `https://xindu.xyz/v1`
or consult https://xindu.xyz/docs for the current model catalog.

You can pass either the `Xindu` model class or Agno's `"provider:model_id"` string syntax:

```python
from agno.agent import Agent
from agno.models.xindu import Xindu

agent = Agent(model=Xindu(id="gpt-5.4-mini"), markdown=True)
# Or using string syntax:
agent = Agent(model="xindu:gpt-5.4-mini", markdown=True)
```

## Resources & Support

### Official Links
- [Website](https://xindu.xyz)
- [Documentation](https://xindu.xyz/docs)

### API Reference
- **Base URL**: `https://xindu.xyz/v1`
