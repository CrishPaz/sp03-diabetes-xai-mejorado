"""Chatbot por voz y texto. Los comandos de la interfaz (tema, idioma, pestaña) se reconocen
con reglas simples; el resto de preguntas va a Gemini. Sin GEMINI_API_KEY responde con el RAG local."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Literal, Optional

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.app.database import log_audit_event

router = APIRouter(tags=["Chatbot"])

TABS = {
    "inicio": ["inicio", "arquitectura", "home", "start"],
    "prediccion": ["prediccion", "calculadora", "prediction", "calculator"],
    "asistente_rag": ["asistente", "rag", "assistant"],
    "evaluacion_estadistica": ["estadistica", "evaluacion", "statistics", "evaluation"],
    "orquestacion_n8n": ["n8n", "orquestador", "orchestrator"],
    "reportes": ["reporte", "reportes", "report", "reports"],
    "lotes": ["lotes", "csv", "batch"],
    "metodologia": ["metodologia", "methodology"],
    "pipeline_v3": ["pipeline", "v3"],
    "bitacora": ["bitacora", "auditoria", "audit", "log"],
}
SYSTEM = ("You are the assistant of SP-03, an academic (non-clinical) web app that estimates type 2 diabetes risk "
          "with explainable AI. Never diagnose or prescribe; recommend clinical confirmation. "
          "Answer briefly in the user's language. If the user asks to change the UI, include an action. "
          'Reply ONLY with JSON: {"reply": "...", "actions": [{"type": "theme|language|tab", "value": "..."}]}. '
          "theme values: dark|light. language values: es|en. tab values: " + ", ".join(TABS) + ".")


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    lang: Literal["es", "en"] = "es"
    via: Literal["texto", "voz"] = "texto"


class Action(BaseModel):
    type: Literal["theme", "language", "tab"]
    value: str


class ChatOut(BaseModel):
    reply: str
    actions: List[Action] = []
    source: str


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def parse_commands(text: str) -> List[Action]:
    """Reglas simples para órdenes de interfaz en español o inglés."""
    t = _norm(text)
    acts: List[Action] = []
    if re.search(r"\b(modo|tema|fondo)\s+(oscuro|noche)\b|\bdark\b", t):
        acts.append(Action(type="theme", value="dark"))
    elif re.search(r"\b(modo|tema|fondo)\s+(claro|de dia)\b|\blight\s*(mode|theme)\b", t):
        acts.append(Action(type="theme", value="light"))
    if re.search(r"\b(ingles|english)\b", t):
        acts.append(Action(type="language", value="en"))
    elif re.search(r"\b(espanol|spanish|castellano)\b", t):
        acts.append(Action(type="language", value="es"))
    if re.search(r"\b(ir a|ve a|abre|abrir|muestra|mostrar|go to|open|show)\b", t):
        for tab, words in TABS.items():
            if any(re.search(rf"\b{w}\b", t) for w in words):
                acts.append(Action(type="tab", value=tab))
                break
    return acts


def _confirm(acts: List[Action], lang: str) -> str:
    es = {"dark": "Modo oscuro activado.", "light": "Modo claro activado.", "en": "Idioma cambiado a inglés.", "es": "Idioma cambiado a español."}
    en = {"dark": "Dark mode on.", "light": "Light mode on.", "en": "Language switched to English.", "es": "Language switched to Spanish."}
    d = en if lang == "en" else es
    parts = [d[a.value] if a.type != "tab" else ((f"Opening tab {a.value}." if lang == "en" else f"Abriendo la pestaña {a.value}.")) for a in acts]
    return " ".join(parts)


def ask_gemini(message: str, lang: str) -> Optional[Dict[str, Any]]:
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        return None
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    try:
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                       headers={"x-goog-api-key": key}, timeout=30,
                       json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
                             "contents": [{"role": "user", "parts": [{"text": f"[lang={lang}] {message}"}]}],
                             "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}})
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return json.loads(text)
    except Exception:
        return None


@router.get("/chat/status")
def chat_status():
    return {"gemini": "ok" if os.getenv("GEMINI_API_KEY") else "sin clave", "modelo": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")}


@router.post("/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    acts = parse_commands(body.message)
    if acts:
        out = ChatOut(reply=_confirm(acts, body.lang), actions=acts, source="comando")
    else:
        g = ask_gemini(body.message, body.lang)
        if g:
            valid = []
            for a in g.get("actions", []) or []:
                try:
                    valid.append(Action(**a))
                except Exception:
                    pass
            out = ChatOut(reply=str(g.get("reply", "")), actions=valid, source="gemini")
        else:
            from backend.app.llm.deepseek_client import guarded_answer
            ans = guarded_answer(body.message)["respuesta"]
            note = ("(Gemini not configured: answer from the local guideline base.) " if body.lang == "en"
                    else "(Gemini no configurado: respuesta desde la base local de guías.) ")
            out = ChatOut(reply=note + ans[:1200], actions=[], source="rag_local")
    log_audit_event("chat", {"via": body.via, "fuente": out.source, "acciones": [a.model_dump() for a in out.actions],
                             "longitud_mensaje": len(body.message)}, endpoint="/chat")
    return out
