import os
import httpx
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.types import Tool, TextContent
from starlette.applications import Starlette
from starlette.routing import Route
import uvicorn

RAG_API_URL = os.getenv("RAG_API_URL", "http://rag-api:8001")
MCP_PORT = int(os.getenv("MCP_PORT", "8080"))

server = Server("techsales-rag")


# ─── Tools ─────────────────────────────────────────────────────────────────
@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_knowledge",
            description=(
                "Durchsucht alle indizierten Dokumente (Excel, PDF, Word, PowerPoint, Markdown) "
                "und gibt eine Antwort mit Quellenangaben zurück. "
                "Nutze dieses Tool für alle Fragen über Kunden, Produkte, Projekte oder Daten "
                "die in deinen Dokumenten gespeichert sind."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Die Frage oder Suchanfrage in natürlicher Sprache",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Anzahl der zu berücksichtigenden Chunks (Standard: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="ingest_documents",
            description=(
                "Indexiert Dokumente aus dem konfigurierten Dokumenten-Ordner neu. "
                "Nutze dieses Tool wenn neue Dateien hinzugefügt wurden."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Optionaler Pfad (Standard: konfigurierter DOCS_PATH)",
                    }
                },
            },
        ),
        Tool(
            name="list_sources",
            description="Listet alle indizierten Dokumente mit Chunk-Anzahl auf.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    async with httpx.AsyncClient(timeout=60.0) as client:

        if name == "search_knowledge":
            resp = await client.post(
                f"{RAG_API_URL}/search",
                json={"query": arguments["query"], "top_k": arguments.get("top_k", 5)},
            )
            resp.raise_for_status()
            data = resp.json()

            sources_text = "\n".join(
                f"  • {s['file_name']} (score: {s['score']})\n    {s['excerpt'][:150]}…"
                for s in data["sources"]
            )
            return [TextContent(
                type="text",
                text=f"**Antwort:**\n{data['answer']}\n\n**Quellen:**\n{sources_text}",
            )]

        elif name == "ingest_documents":
            resp = await client.post(
                f"{RAG_API_URL}/ingest",
                json={"path": arguments.get("path")},
            )
            resp.raise_for_status()
            data = resp.json()
            sources_list = "\n".join(f"  • {s}" for s in data["sources"])
            return [TextContent(
                type="text",
                text=f"✅ {data['indexed']} Chunks indexiert.\n\nDateien:\n{sources_list}",
            )]

        elif name == "list_sources":
            resp = await client.get(f"{RAG_API_URL}/sources")
            resp.raise_for_status()
            sources = resp.json()
            if not sources:
                return [TextContent(type="text", text="Keine Dokumente indexiert.")]
            lines = "\n".join(
                f"  • {s['file_name']} ({s['chunks']} Chunks)" for s in sources
            )
            return [TextContent(type="text", text=f"**Indexierte Dokumente:**\n{lines}")]

        else:
            return [TextContent(type="text", text=f"Unbekanntes Tool: {name}")]


# ─── SSE Transport ─────────────────────────────────────────────────────────
sse = SseServerTransport("/messages/")

async def handle_sse(request):
    async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
        await server.run(streams[0], streams[1], server.create_initialization_options())

async def handle_messages(request):
    await sse.handle_post_message(request.scope, request.receive, request._send)

starlette_app = Starlette(
    routes=[
        Route("/sse", endpoint=handle_sse),
        Route("/messages/", endpoint=handle_messages, methods=["POST"]),
    ]
)

if __name__ == "__main__":
    uvicorn.run(starlette_app, host="0.0.0.0", port=MCP_PORT)
