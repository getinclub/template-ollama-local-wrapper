# pyrefly: ignore [missing-import]
import pytest
from unittest.mock import patch
from client import OllamaClient

def test_model_switch():
    client = OllamaClient()
    assert client.current_model == "llama3", "Initial model should be llama3"
    
    client.switch_model("nomic-embed-text")
    assert client.current_model == "nomic-embed-text", "Model failed to switch to nomic-embed-text"

@patch('client.requests.post')
def test_generate_text(mock_post):
    # Setup mock response
    class MockResponse:
        status_code = 200
        def json(self):
            return {"response": "Mocked LLM answer"}
            
    mock_post.return_value = MockResponse()
    
    client = OllamaClient()
    response = client.generate_text("Hello")
    
    # Verify requests.post was called with the right parameters
    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    
    assert "/api/generate" in args[0], "Must hit the /api/generate endpoint"
    assert kwargs.get("json", {}).get("model") == "llama3", "Must pass the current_model to the API"
    assert kwargs.get("json", {}).get("prompt") == "Hello", "Must pass the prompt to the API"
    assert kwargs.get("json", {}).get("stream") is False, "We recommend setting stream: False for standard REST usage"
    
    assert response == "Mocked LLM answer", "Did not parse the 'response' key from the JSON correctly"

@patch('client.requests.post')
def test_generate_embeddings(mock_post):
    # Setup mock response
    class MockResponse:
        status_code = 200
        def json(self):
            return {"embedding": [0.1, 0.2, 0.3]}
            
    mock_post.return_value = MockResponse()
    
    client = OllamaClient()
    client.switch_model("nomic-embed-text")
    embedding = client.generate_embeddings("Hello")
    
    # Verify requests.post was called with the right parameters
    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    
    assert "/api/embeddings" in args[0], "Must hit the /api/embeddings endpoint"
    assert kwargs.get("json", {}).get("model") == "nomic-embed-text", "Must pass the current_model to the API"
    assert kwargs.get("json", {}).get("prompt") == "Hello", "Must pass the prompt to the API"
    
    assert embedding == [0.1, 0.2, 0.3], "Did not parse the 'embedding' key from the JSON correctly"
