import requests

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.current_model = "llama3"

    def switch_model(self, model_name: str):
        """
        Hot-swap the current model to be used by the client.
        """
        # TODO: Implement model switching
        pass

    def generate_text(self, prompt: str) -> str:
        """
        Send a request to /api/generate using the current model.
        Return the generated response string.
        (Note: set "stream": False in your JSON payload for easier parsing)
        """
        # TODO: Implement the REST API call using the requests library
        pass

    def generate_embeddings(self, text: str) -> list[float]:
        """
        Send a request to /api/embeddings using the current model.
        Return the embedding vector (list of floats).
        """
        # TODO: Implement the REST API call using the requests library
        pass
