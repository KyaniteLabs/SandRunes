# SandRunes Python SDK (`sandrunes`)

Zero-dependency Python 3.10+ client for local and Fleet Mesh SandRunes inference servers (OpenAI, Anthropic, Ollama, and Mesh endpoints).

```python
from sandrunes_sdk import SandRunesClient

client = SandRunesClient("http://127.0.0.1:8080", default_priority="interactive")
reply = client.chat([{"role": "user", "content": "Hello!"}], model="qwen3:4b")
print(reply["choices"][0]["message"]["content"])
```
