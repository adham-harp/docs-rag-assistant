def test_health_empty_index(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "embedder": "hash",
        "llm": "extractive",
        "documents": 0,
        "chunks": 0,
    }
