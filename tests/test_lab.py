"""Pruebas de la práctica: chatbot por comandos, bitácora de auditoría y motor Streamlit."""
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.routers.chat_router import parse_commands

client = TestClient(app)


def test_commands_es_en():
    assert [(a.type, a.value) for a in parse_commands("Modo oscuro")] == [("theme", "dark")]
    assert [(a.type, a.value) for a in parse_commands("Cambia a Inglés")] == [("language", "en")]
    assert [(a.type, a.value) for a in parse_commands("switch to light mode")] == [("theme", "light")]
    assert [(a.type, a.value) for a in parse_commands("ir a la bitácora")] == [("tab", "bitacora")]
    assert parse_commands("¿Qué es la diabetes?") == []


def test_chat_and_audit_log():
    r = client.post("/chat", json={"message": "Modo oscuro", "lang": "es", "via": "voz"}).json()
    assert r["actions"] == [{"type": "theme", "value": "dark"}] and r["source"] == "comando"
    client.post("/audit/ui", json={"accion": "language", "valor": "en", "origen": "boton"})
    a = client.get("/audit?limit=20").json()
    assert a["motor"] in ("sqlite", "postgresql") and a["total"] > 0
    assert {"chat", "ui"} <= set(a["por_evento"])


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../streamlit_app/app.py", default_timeout=180).run()
    assert not at.exception
