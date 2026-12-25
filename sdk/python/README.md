# SandRunes Python SDK (`sandrunes-sdk`)

Zero-dependency Python 3.10+ client for local and Fleet Mesh SandRunes inference servers (OpenAI, Anthropic, Ollama, and Mesh endpoints).

```python
from sandrunes_sdk import SandRunesClient

client = SandRunesClient("http://127.0.0.1:8080", default_priority="interactive")
reply = client.chat([{"role": "user", "content": "Hello!"}], model="qwen3:4b")
print(reply["choices"][0]["message"]["content"])
```

If inference and control endpoints use separate ports, explicitly set the trusted control endpoint:

```python
client = SandRunesClient("http://127.0.0.1:8080", control_url="http://127.0.0.1:8088")
```

The SDK does not infer a control endpoint from HTTP 404 or replay requests to a different port. The equivalent TypeScript option is `controlUrl`.
