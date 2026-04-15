# TechSales-RAG

Lokaler RAG-Stack mit MCP-Integration für Claude Desktop.
Alle Komponenten laufen als Container via Podman.

## Architektur

```
Claude Desktop
    │ SSE (HTTP :8080)
    ▼
[mcp-server]  ──HTTP──▶  [rag-api]  ──▶  [chromadb]
                                    ──▶  [ollama]

[watcher] ──────────────────────────────▶ [chromadb]
  beobachtet /docs                         indexiert sofort
```

## Container-Übersicht

| Container  | Image          | Port  | Zweck                              |
|------------|----------------|-------|------------------------------------|
| mcp-server | custom Python  | 8080  | SSE-Endpunkt für Claude Desktop    |
| rag-api    | custom Python  | 8001  | FastAPI: /search /ingest /sources  |
| chromadb   | chromadb/chroma| 8000  | Vektordatenbank (lokal)            |
| ollama     | ollama/ollama  | 11434 | Embeddings (nomic-embed-text)      |
| watcher    | custom Python  | –     | Folder-Watching, auto-Indexierung  |

## Voraussetzungen

- [Podman Desktop](https://podman-desktop.io/) installiert
- `podman-compose` installiert: `brew install podman-compose`

## Setup

### 1. Dokumenten-Pfad konfigurieren

Öffne `.env` und setze deinen Dokumenten-Ordner:

```env
DOCS_PATH=/Users/cayo/Documents/TechSales
```

### 2. Datenordner anlegen

```bash
mkdir -p ~/TechSales-RAG/data/chroma
mkdir -p ~/TechSales-RAG/data/ollama
```

### 3. Container starten

```bash
cd ~/TechSales-RAG
podman-compose up -d --build
```

### 4. Embedding-Modell in Ollama laden

Einmalig nach dem ersten Start:

```bash
podman exec -it techsales-ollama ollama pull nomic-embed-text
podman exec -it techsales-ollama ollama pull llama3
```

### 5. Erstmalige Bulk-Indexierung

Alle bestehenden Dokumente einmalig indexieren:

```bash
curl -X POST http://localhost:8001/ingest
```

Ab jetzt übernimmt der **Watcher** automatisch – neue oder geänderte
Dateien im Docs-Ordner werden innerhalb von ~3 Sekunden indexiert.

### 6. Claude Desktop konfigurieren

Öffne `~/Library/Application Support/Claude/claude_desktop_config.json`
und füge hinzu:

```json
{
  "mcpServers": {
    "techsales-rag": {
      "url": "http://localhost:8080/sse"
    }
  }
}
```

Claude Desktop neu starten – fertig!

## Dokumente hinzufügen

Einfach Dateien in den konfigurierten Docs-Ordner legen:

```bash
cp ~/Downloads/angebote_Q2.xlsx /Users/cayo/Documents/TechSales/
# → Watcher erkennt die Datei und indexiert sie automatisch
```

Der Watcher:
- erkennt neue und geänderte Dateien sofort
- löscht alte Chunks der Datei vor dem Re-Indexieren (kein Duplikat-Problem)
- wartet 3 Sekunden nach dem letzten Write-Event (Entprellung)
- unterstützt Unterordner (recursive)

## Nutzung in Claude Desktop

- *"Was weißt du über Kunde Müller AG?"*
- *"Zeig mir alle Angebote aus dem letzten Quartal"*
- *"Welche Produkte haben wir an TechCorp verkauft?"*
- *"Welche Dokumente sind indexiert?"*
- *"Indexiere alle Dokumente neu"* (manueller Bulk-Reset)

## Nützliche Befehle

```bash
# Status aller Container
podman-compose ps

# Watcher-Log live verfolgen
podman-compose logs -f watcher

# API-Log
podman-compose logs -f rag-api

# Indexierte Quellen anzeigen
curl http://localhost:8001/sources | python3 -m json.tool

# Direkte Suche testen
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Kunde Müller", "top_k": 5}'

# Bulk-Reindex (alle Dokumente neu einlesen)
curl -X POST http://localhost:8001/ingest

# Alles stoppen
podman-compose down

# Alles stoppen + Daten löschen (Vorsicht!)
podman-compose down -v
```

## Unterstützte Dateiformate

| Format     | Erweiterung |
|------------|-------------|
| Excel      | `.xlsx`     |
| PDF        | `.pdf`      |
| Word       | `.docx`     |
| PowerPoint | `.pptx`     |
| Markdown   | `.md`       |
| Text       | `.txt`      |
| CSV        | `.csv`      |

## Troubleshooting

**Watcher indexiert nicht:**
```bash
podman-compose logs watcher
# Prüfen ob /docs korrekt gemountet ist
podman exec -it techsales-watcher ls /docs
```

**Ollama antwortet nicht:**
```bash
podman exec -it techsales-ollama ollama list
```

**ChromaDB leer nach Neustart:**
Sicherstellen dass `./data/chroma` existiert und im `.env` korrekt gesetzt ist.

**Claude Desktop sieht den MCP-Server nicht:**
```bash
curl http://localhost:8080/sse
# Sollte eine SSE-Verbindung öffnen
```
