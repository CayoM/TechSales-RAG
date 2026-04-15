from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging
import os
from collections import deque
from pathlib import Path

from rag_engine import build_index, search as rag_search, ingest_documents, list_sources
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# In-Memory Log Buffer (letzte 200 Einträge)
_log_buffer: deque = deque(maxlen=200)

class _BufferHandler(logging.Handler):
    _fmt = logging.Formatter()

    def emit(self, record):
        _log_buffer.append({
            "time": self._fmt.formatTime(record, "%H:%M:%S"),
            "level": record.levelname,
            "msg": record.getMessage(),
        })

_buf_handler = _BufferHandler()
_buf_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_buf_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_index()
    yield


app = FastAPI(title="TechSales RAG API", lifespan=lifespan)


# ─── Schemas ───────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResult(BaseModel):
    answer: str
    sources: list[dict]

class IngestRequest(BaseModel):
    path: str | None = None


# ─── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResult)
def search(req: SearchRequest):
    try:
        result = rag_search(req.query, req.top_k)
        return SearchResult(**result)
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(req: IngestRequest = IngestRequest()):
    try:
        return ingest_documents(req.path)
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sources")
def sources():
    return list_sources()


# ─── OpenAI-kompatibler Endpoint (für Open WebUI) ──────────────────────────

@app.get("/v1/models")
def openai_models():
    return {
        "object": "list",
        "data": [{
            "id": "techsales-rag",
            "object": "model",
            "owned_by": "local",
        }]
    }


@app.post("/v1/chat/completions")
def openai_chat(req: dict):
    # Letzte User-Nachricht extrahieren
    messages = req.get("messages", [])
    query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    if not query:
        raise HTTPException(status_code=400, detail="Keine User-Nachricht gefunden")

    try:
        result = rag_search(query, top_k=5)
        answer = result.get("answer", "")
        sources = result.get("sources", [])

        # Quellen ans Ende der Antwort anhängen
        if sources:
            src_text = "\n\n---\n**Quellen:** " + " | ".join(
                f"{s['file_name']} ({s['score']}%)" for s in sources
            )
            answer += src_text

        return {
            "id": "rag-1",
            "object": "chat.completion",
            "model": "techsales-rag",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
    except Exception as e:
        logger.error(f"OpenAI endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/logs")
def get_logs():
    return list(_log_buffer)


@app.get("/config")
def get_config():
    return {
        "llm_model":        settings.llm_model,
        "embed_model":      settings.embed_model,
        "docs_path":        settings.docs_path,
        "chroma_host":      settings.chroma_host,
        "chroma_port":      settings.chroma_port,
        "ollama_base_url":  settings.ollama_base_url,
        "chroma_collection": settings.chroma_collection,
    }


@app.get("/admin", response_class=HTMLResponse)
def admin_panel():
    docs = list(Path(settings.docs_path).rglob("*") if Path(settings.docs_path).exists() else [])
    excel_files = [f for f in docs if f.suffix.lower() in {".xlsx", ".csv"} and not f.name.startswith("~$")]
    semantic_files_count = len(list_sources())

    excel_rows = "".join(
        f"<tr><td>📊</td><td>{f.name}</td><td>{f.stat().st_size // 1024} KB</td></tr>"
        for f in excel_files
    )

    return f"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="15">
  <title>TechSales RAG – Admin</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: system-ui, sans-serif; background: #0f1117; color: #e2e8f0; padding: 24px; }}
    h1 {{ font-size: 1.4rem; color: #7dd3fc; margin-bottom: 20px; }}
    h2 {{ font-size: 1rem; color: #94a3b8; margin: 20px 0 10px; text-transform: uppercase; letter-spacing: .05em; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: #1e293b; border-radius: 10px; padding: 16px; }}
    .card .val {{ font-size: 1.8rem; font-weight: 700; color: #7dd3fc; }}
    .card .lbl {{ font-size: .8rem; color: #64748b; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; margin-bottom: 24px; }}
    th {{ background: #334155; padding: 10px 14px; text-align: left; font-size: .8rem; color: #94a3b8; }}
    td {{ padding: 8px 14px; font-size: .85rem; border-top: 1px solid #334155; }}
    .log-box {{ background: #1e293b; border-radius: 10px; padding: 14px; height: 320px; overflow-y: auto; font-family: monospace; font-size: .78rem; }}
    .INFO {{ color: #86efac; }} .WARNING {{ color: #fde68a; }} .ERROR {{ color: #fca5a5; }} .CRITICAL {{ color: #f87171; font-weight:700; }}
    .cfg {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .cfg-row {{ background: #1e293b; border-radius: 8px; padding: 10px 14px; }}
    .cfg-row .k {{ font-size: .75rem; color: #64748b; }} .cfg-row .v {{ font-size: .9rem; color: #e2e8f0; word-break: break-all; }}
    a.btn {{ display:inline-block; margin-top:8px; padding:8px 16px; background:#3b82f6; border-radius:6px; color:#fff; text-decoration:none; font-size:.85rem; }}
    a.btn:hover {{ background:#2563eb; }}
  </style>
</head>
<body>
  <h1>🤖 TechSales RAG — Admin Panel</h1>

  <div class="grid">
    <div class="card"><div class="val">{semantic_files_count}</div><div class="lbl">Indexierte Dateien (ChromaDB)</div></div>
    <div class="card"><div class="val">{len(excel_files)}</div><div class="lbl">Excel/CSV Dateien (pandas)</div></div>
    <div class="card"><div class="val">{settings.llm_model}</div><div class="lbl">Aktives LLM</div></div>
    <div class="card"><div class="val">{settings.embed_model}</div><div class="lbl">Embedding-Modell</div></div>
  </div>

  <h2>📊 Excel / CSV Dateien (direkte pandas-Abfrage)</h2>
  <table>
    <tr><th></th><th>Dateiname</th><th>Größe</th></tr>
    {excel_rows or '<tr><td colspan="3" style="color:#64748b;padding:12px">Keine Excel-Dateien gefunden</td></tr>'}
  </table>

  <h2>⚙️ Konfiguration</h2>
  <div class="cfg">
    <div class="cfg-row"><div class="k">LLM Model</div><div class="v">{settings.llm_model}</div></div>
    <div class="cfg-row"><div class="k">Embed Model</div><div class="v">{settings.embed_model}</div></div>
    <div class="cfg-row"><div class="k">Docs Path</div><div class="v">{settings.docs_path}</div></div>
    <div class="cfg-row"><div class="k">Ollama URL</div><div class="v">{settings.ollama_base_url}</div></div>
    <div class="cfg-row"><div class="k">ChromaDB</div><div class="v">{settings.chroma_host}:{settings.chroma_port}</div></div>
    <div class="cfg-row"><div class="k">Collection</div><div class="v">{settings.chroma_collection}</div></div>
  </div>
  <a class="btn" href="/sources">📄 Indexierte Quellen (JSON)</a>
  <a class="btn" href="/logs">📋 Logs (JSON)</a>

  <h2>💬 RAG Chat</h2>
  <div style="background:#1e293b;border-radius:10px;padding:16px;margin-bottom:24px">
    <div id="chat-history" style="height:280px;overflow-y:auto;margin-bottom:12px;display:flex;flex-direction:column;gap:8px"></div>
    <div style="display:flex;gap:8px">
      <input id="chat-input" type="text" placeholder="Frage stellen, z.B.: Welche renewals stehen diesen Monat an?"
        style="flex:1;background:#0f1117;border:1px solid #334155;border-radius:6px;padding:10px;color:#e2e8f0;font-size:.9rem"
        onkeydown="if(event.key==='Enter')sendChat()">
      <button onclick="sendChat()"
        style="background:#3b82f6;border:none;border-radius:6px;padding:10px 18px;color:#fff;cursor:pointer;font-size:.9rem">Senden</button>
    </div>
  </div>

  <h2>📋 Live Logs <small style="color:#475569">(auto-refresh 15s)</small></h2>
  <div class="log-box" id="logs">
    {"".join(f'<div class="{e["level"]}"><span style="color:#475569">{e["time"]}</span> <b>[{e["level"]}]</b> {e["msg"]}</div>' for e in reversed(list(_log_buffer)))}
  </div>

<script>
async function sendChat() {{
  const input = document.getElementById('chat-input');
  const history = document.getElementById('chat-history');
  const query = input.value.trim();
  if (!query) return;
  input.value = '';

  // User-Bubble
  history.innerHTML += `<div style="align-self:flex-end;background:#3b82f6;border-radius:10px 10px 2px 10px;padding:8px 12px;max-width:80%;font-size:.88rem">${{query}}</div>`;
  history.innerHTML += `<div id="thinking" style="color:#64748b;font-size:.8rem">⏳ Denke nach...</div>`;
  history.scrollTop = history.scrollHeight;

  try {{
    const res = await fetch('/search', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{query, top_k: 5}})
    }});
    const data = await res.json();
    document.getElementById('thinking')?.remove();

    const sources = (data.sources || []).map(s =>
      `<span style="color:#475569;font-size:.75rem">📄 ${{s.file_name}} (${{s.score}}%)</span>`
    ).join(' ');

    history.innerHTML += `
      <div style="align-self:flex-start;background:#1e3a5f;border-radius:10px 10px 10px 2px;padding:10px 14px;max-width:90%;font-size:.88rem">
        <pre style="white-space:pre-wrap;font-family:inherit;margin:0">${{data.answer}}</pre>
        ${{sources ? `<div style="margin-top:6px">${{sources}}</div>` : ''}}
      </div>`;
  }} catch(e) {{
    document.getElementById('thinking')?.remove();
    history.innerHTML += `<div style="color:#fca5a5;font-size:.85rem">❌ Fehler: ${{e.message}}</div>`;
  }}
  history.scrollTop = history.scrollHeight;
}}
</script>
</body>
</html>"""
