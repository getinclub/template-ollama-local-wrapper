# Local 'Air-Gapped' API Client

## Objective
Many enterprise clients (Legal, Medical, Finance) cannot legally send user data to cloud APIs like OpenAI or Anthropic. You must run models locally.

Your goal is to build a Python client that communicates with a local **Ollama** instance via its REST API (port 11434).

**The Twist:** You must implement a "Model Switcher" within the client. Your client should be able to hot-swap between `llama3` (for text generation) and `nomic-embed-text` (for generating embeddings) on the fly.

## Instructions
1. Open `client.py`.
2. Implement the `switch_model(model_name)` function to update the class's state.
3. Implement `generate_text(prompt)` to send a POST request to `http://localhost:11434/api/generate` with the currently active model. Return the response string.
4. Implement `generate_embeddings(text)` to send a POST request to `http://localhost:11434/api/embeddings` with the currently active model. Return the list of floats.
5. Note: You should use the `requests` library. You do not need to have Ollama running to pass the automated tests, as we mock the API responses.

## Setup
```bash
pip install -r requirements.txt
```

## Running Tests
```bash
pytest test_client.py
```
