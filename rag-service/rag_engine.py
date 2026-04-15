import hashlib
import logging
import re
from pathlib import Path

import chromadb
import httpx

from config import settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md", ".txt"}
# Excel/CSV werden nicht in ChromaDB indexiert – sie werden direkt per pandas abgefragt
CHUNK_SIZE = 400
CHUNK_OVERLAP = 40
MAX_CHUNK_CHARS = 1200  # nomic-embed-text Kontextlimit (~2048 Tokens)


# ─── ChromaDB ──────────────────────────────────────────────────────────────

def get_collection():
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection(
        settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


# ─── Ollama ────────────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    resp = httpx.post(
        f"{settings.ollama_base_url}/api/embeddings",
        json={"model": settings.embed_model, "prompt": text},
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def generate(prompt: str) -> str:
    resp = httpx.post(
        f"{settings.ollama_base_url}/api/generate",
        json={"model": settings.llm_model, "prompt": prompt, "stream": False},
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["response"]


# ─── Dokument-Parser ───────────────────────────────────────────────────────

def _parse_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _parse_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _parse_xlsx(path: str) -> str:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        headers: list[str] | None = None
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() if c is not None else "" for c in row]
            if headers is None:
                # Erste nicht-leere Zeile als Header verwenden
                if any(c for c in cells):
                    headers = cells
                continue
            if not any(c for c in cells):
                continue
            # Jede Zeile als "Spalte: Wert | Spalte: Wert" formatieren
            row_text = " | ".join(
                f"{h}: {v}" for h, v in zip(headers, cells) if v
            )
            if row_text:
                parts.append(f"[{sheet_name}] {row_text}")
    wb.close()
    # Zeilen zu Gruppen von 5 zusammenfassen für besseren Kontext
    groups = []
    for i in range(0, len(parts), 5):
        groups.append("\n".join(parts[i:i+5]))
    return "\n\n".join(groups)


def _parse_pptx(path: str) -> str:
    from pptx import Presentation
    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = [
            shape.text.strip()
            for shape in slide.shapes
            if hasattr(shape, "text") and shape.text.strip()
        ]
        if texts:
            slides.append(f"[Slide {i}]\n" + "\n".join(texts))
    return "\n\n".join(slides)


def parse_document(path: str) -> str:
    ext = Path(path).suffix.lower()
    parsers = {
        ".pdf": _parse_pdf,
        ".docx": _parse_docx,
        ".xlsx": _parse_xlsx,
        ".pptx": _parse_pptx,
    }
    parser = parsers.get(ext)
    if parser:
        return parser(path)
    return Path(path).read_text(encoding="utf-8", errors="ignore")


# ─── Text-Chunking ─────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 < size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) + 1 < size:
                        current = (current + " " + sent).strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = sent
            else:
                current = para

    if current:
        chunks.append(current)

    # Sicherheitsnetz: Chunks die das Modell-Limit überschreiten hart kappen
    return [c[:MAX_CHUNK_CHARS] for c in chunks] if chunks else [text[:MAX_CHUNK_CHARS]]


# ─── Structured Query Engine ───────────────────────────────────────────────

ANALYTICAL_KEYWORDS = [
    "wie viele", "wie viel", "wann", "datum", "ablaufen", "ablauf", "expir",
    "nächste", "nächsten", "demnächst", "bald", "bevorstehend", "bis zum",
    "diesen monat", "nächsten monat", "quartal", "renewal", "renewals",
    "verlänger", "vertragsende", "end date", "summe", "anzahl", "gesamt",
    "total", "liste", "auflist", "zeig alle", "alle kunden", "sortier",
    "wieviel", "wann läuft", "läuft ab", "enddatum", "startdatum",
    "kunden", "kunde", "accounts", "account", "konto", "zeig", "was sind",
    "welche", "zeige", "gib mir", "zeig mir",
]


def is_analytical_query(query: str) -> bool:
    q = query.lower()
    # Keyword-Match
    if any(kw in q for kw in ANALYTICAL_KEYWORDS):
        return True
    # Dateiname einer Excel im Query → direkt strukturiert behandeln
    docs_path = Path(settings.docs_path)
    excel_files = list(docs_path.rglob("*.xlsx")) + list(docs_path.rglob("*.csv"))
    return any(f.stem.lower().split("_")[0] in q or
               any(word in q for word in f.stem.lower().replace("_", " ").split())
               for f in excel_files)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# Übersetzung häufiger deutscher Begriffe → Englisch für Column-Matching
_DE_EN = {
    "kunde": "customer", "kunden": "customer", "kundenname": "customer name",
    "datum": "end date", "enddatum": "end date", "startdatum": "start date",
    "nr": "number", "num": "number", "nummer": "number",
    "preis": "price", "produkt": "product", "beschreibung": "description",
    "vertrag": "agreement", "währung": "currency",
    "umsatz": "revenue", "bestellung": "order", "name": "name",
    "typ": "type", "land": "country", "segment": "segment", "owner": "owner",
}


def _best_name_column(df) -> str:
    """Findet die beste 'Name'-Spalte in einem DataFrame (für Kundenlisten etc.)."""
    cols = list(df.columns)
    # Priorität: exakt "Name" enthaltende Spalten, keine IDs/Typen/Records
    preferred = [c for c in cols
                 if "name" in c.lower()
                 and "id" not in c.lower()
                 and "type" not in c.lower()
                 and "record" not in c.lower()]
    return preferred[0] if preferred else cols[0]


def _find_best_column(term: str, cols: list[str], prefer_prefix: str = "") -> str | None:
    """Findet die beste Spalte für einen Begriff via Übersetzung + Substring-Match."""
    # Übersetzen und als Suchphrase normalisieren
    term_en = " ".join(_DE_EN.get(w, w) for w in term.lower().split())
    cols_lower = [c.lower() for c in cols]

    # 1. Exakter Substring-Match nach Übersetzung
    candidates = [c for c, cl in zip(cols, cols_lower) if term_en in cl]
    # 2. Fallback: originaler Term als Substring
    if not candidates:
        candidates = [c for c, cl in zip(cols, cols_lower) if term.lower() in cl]
    # 3. Fallback: einzelne Wörter des übersetzten Terms
    if not candidates:
        for word in term_en.split():
            if len(word) > 2:
                candidates = [c for c, cl in zip(cols, cols_lower) if word in cl]
                if candidates:
                    break

    if not candidates:
        return None

    # Preferred prefix zuerst (z.B. "Renewal" vor "Original" bei Renewal-Queries)
    if prefer_prefix:
        preferred = [c for c in candidates if c.lower().startswith(prefer_prefix.lower())]
        if preferred:
            return preferred[0]
    return candidates[0]


def _select_columns(query: str, df, pd, file_key: str = "") -> "pd.DataFrame":
    """Spaltenauswahl: parst den Teil nach 'nur/bitte nur' als kommagetrennte Liste
    und matched jeden Begriff gegen echte Spaltennamen – kein hardcodiertes Mapping."""

    explicit_markers = ["bitte nur", "nur "]
    q = query.lower()

    # Fragment nach dem Marker extrahieren
    col_fragment = None
    for marker in explicit_markers:
        idx = q.find(marker)
        if idx != -1:
            col_fragment = q[idx + len(marker):]
            break
    if col_fragment is None:
        return df

    cols = list(df.columns)
    if len(cols) <= 3:
        return df

    # Fragment in einzelne Terme aufteilen (Trennzeichen: Komma, "und", "sowie")
    import re as _re
    col_fragment = col_fragment.strip().rstrip("ausgeben anzeigen").strip()
    raw_terms = _re.split(r"[,;]|\s+und\s+|\s+sowie\s+|\s+oder\s+", col_fragment)
    terms = [t.strip(".,!? ") for t in raw_terms if t.strip(".,!? ")]
    # "ausgeben"/"anzeigen" am Ende entfernen
    terms = [t for t in terms if t not in {"ausgeben", "anzeigen", "zeigen", "nur", "bitte"}]

    # Bevorzugtes Spalten-Prefix ableiten (bei Renewal-Queries "Renewal" bevorzugen)
    prefer = "renewal" if any(kw in q for kw in ["renewal", "renewals", "verlänger"]) else ""

    matched_cols: list[str] = []
    for term in terms:
        col = _find_best_column(term, cols, prefer_prefix=prefer)
        if col and col not in matched_cols:
            matched_cols.append(col)

    if matched_cols:
        logger.info(f"Spaltenauswahl: {matched_cols} (aus Termen: {terms})")
        return df[matched_cols]
    return df


def _detect_value_filter(query: str, df, pd) -> "pd.DataFrame | None":
    """Erkennt Column=Value Filter in natürlicher Sprache und wendet sie an.
    Beispiele: 'Stage ist Open', 'wo Tier = 1', 'nur Segment Enterprise'
    Funktioniert mit JEDER Spalte, kein Template nötig."""
    import re as _re

    # Nur den Teil VOR "bitte nur"/"nur " für Filter-Erkennung verwenden
    # (der Rest enthält Spalten-Auswahlbegriffe, keine Filter-Werte)
    q_full = query.lower()
    for marker in ["bitte nur", "nur "]:
        idx = q_full.find(marker)
        if idx != -1:
            q_full = q_full[:idx]
    q = q_full.strip()

    cols = list(df.columns)
    cols_lower = [c.lower() for c in cols]

    # Muster: "<spalte> [ist|=|:] <wert>" oder "nach <spalte> <wert>"
    # Spaltenname in Query suchen (längste Übereinstimmung zuerst)
    matched_col = None
    matched_val = None

    for col, col_lower in sorted(zip(cols, cols_lower), key=lambda x: -len(x[1])):
        # Direkter Spaltenname in Query
        if col_lower in q:
            # Wert nach dem Spaltennamen extrahieren
            pattern = re.escape(col_lower) + r'\s*(?:ist|=|:|==|sind|von|mit)?\s*["\']?([^"\'?,!.]+)["\']?'
            m = _re.search(pattern, q)
            if m:
                matched_col = col
                matched_val = m.group(1).strip()
                break
        # Übersetzter Spaltenname
        col_en = " ".join(_DE_EN.get(w, w) for w in col_lower.split())
        if col_en != col_lower and col_en in q:
            pattern = re.escape(col_en) + r'\s*(?:ist|=|:|==|sind|von|mit)?\s*["\']?([^"\'?,!.]+)["\']?'
            m = _re.search(pattern, q)
            if m:
                matched_col = col
                matched_val = m.group(1).strip()
                break

    if not matched_col or not matched_val:
        return None

    # Trailing-Verben und Stopwörter vom Wert abschneiden
    trail_words = {"ist", "sind", "sein", "war", "bitte", "und", "oder",
                   "ausgeben", "anzeigen", "zeigen", "nur", "alle"}
    val_words = matched_val.strip().split()
    while val_words and val_words[-1].lower() in trail_words:
        val_words.pop()
    matched_val = " ".join(val_words).strip()

    if not matched_val:
        return None

    # Filter anwenden: alle Wörter des Suchbegriffs müssen im Spaltenwert vorkommen
    col_series = df[matched_col].astype(str).str.lower()
    val_words = matched_val.lower().split()
    mask = col_series.apply(lambda cell: all(w in cell for w in val_words))
    filtered = df[mask]
    logger.info(f"Value-Filter: {matched_col} enthält '{matched_val}' → {len(filtered)} Treffer")
    return filtered if len(filtered) > 0 else None


def _default_renewal_columns(df, pd) -> "pd.DataFrame":
    """Wählt die wichtigsten Spalten für Renewal-Übersichten automatisch aus."""
    cols = list(df.columns)
    cols_lower = [c.lower() for c in cols]

    priority_patterns = [
        # Kundenname zuerst
        ["customer name", "account name", "client name", "end user", "sold to ibm domestic client name"],
        # Produkt
        ["renewal product description", "product description", "product name", "renewal part description"],
        # Enddatum
        ["end date", "warranty end date", "renewal date"],
        # Preis / ACV
        ["net new acv", "usd extended price", "local extended price", "total price", "price"],
        # Typ / Status
        ["renewal type description", "renewal type", "business model"],
    ]

    selected: list[str] = []
    for patterns in priority_patterns:
        for pat in patterns:
            for col, cl in zip(cols, cols_lower):
                if pat in cl and col not in selected:
                    selected.append(col)
                    break
            if len(selected) > len(priority_patterns) - 1:
                break

    if len(selected) >= 2:
        logger.info(f"Standard-Renewal-Spalten: {selected}")
        return df[selected]
    return df


def _to_markdown_table(df) -> str:
    """Konvertiert einen DataFrame in eine Markdown-Tabelle."""
    if df.empty:
        return "_Keine Ergebnisse gefunden._"

    # Spalten auf vernünftige Breite kürzen
    def trunc(val, n=40):
        s = str(val)
        return s if len(s) <= n else s[:n - 1] + "…"

    headers = list(df.columns)
    rows = df.values.tolist()

    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    data_lines = [
        "| " + " | ".join(trunc(cell) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + data_lines)


def _apply_query_template(query: str, df, pd) -> object | None:
    """Generische Query-Auswertung: Datum-Filter, Value-Filter, Anzahl, Alles zeigen."""
    q = query.lower()
    today = pd.Timestamp.today()

    # 1. Datum-Filter: Renewals / ablaufende Verträge
    if any(kw in q for kw in ["demnächst", "bald", "bevorstehend", "ablauf", "läuft ab",
                                "expir", "renewal", "renewals", "verlänger",
                                "diesen monat", "nächsten monat", "nächste woche",
                                "diese woche", "nächsten monat"]):
        date_col = next((c for c in df.columns if "end date" in c.lower()), None)
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            if "diese woche" in q or "nächste woche" in q:
                # Montag bis Sonntag der nächsten Woche
                days_to_next_monday = (7 - today.weekday()) % 7 or 7
                week_start = today + pd.Timedelta(days=days_to_next_monday)
                week_end = week_start + pd.Timedelta(days=6)
                result = df[(df[date_col] >= week_start) &
                            (df[date_col] <= week_end)].sort_values(date_col)
            elif "diesen monat" in q:
                result = df[(df[date_col].dt.year == today.year) &
                            (df[date_col].dt.month == today.month)].sort_values(date_col)
            elif "nächsten monat" in q:
                next_month = today.replace(day=1) + pd.DateOffset(months=1)
                result = df[(df[date_col].dt.year == next_month.year) &
                            (df[date_col].dt.month == next_month.month)].sort_values(date_col)
            else:
                days = 30 if "30" in q else 60 if "60" in q else 180 if ("180" in q or "halbjahr" in q) else 365 if ("365" in q or "jahr" in q) else 90
                result = df[(df[date_col] >= today) &
                            (df[date_col] <= today + pd.Timedelta(days=days))].sort_values(date_col)

            # Explizite Spaltenauswahl aus Query; sonst Standard-Renewal-Spalten
            has_explicit = any(m in q for m in ["bitte nur", "nur "])
            if has_explicit:
                return _select_columns(query, result, pd)
            else:
                return _default_renewal_columns(result, pd)

    # 2. Anzahl
    if any(kw in q for kw in ["wie viele", "wie viel", "anzahl", "wieviel"]):
        return f"{len(df)} Einträge gesamt"

    # 3. Column=Value Filter (generisch, funktioniert mit jeder Spalte)
    filtered = _detect_value_filter(query, df, pd)
    if filtered is not None:
        return _select_columns(query, filtered, pd)

    # 4. Alles anzeigen (kein spezifischer Filter erkannt → alle Zeilen zurückgeben)
    return _select_columns(query, df, pd)


def _load_df_smart(path) -> "pd.DataFrame":
    """Lädt Excel/CSV und repariert 'Unnamed'-Header automatisch."""
    import pandas as pd
    df = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path)
    unnamed = sum(1 for c in df.columns if str(c).startswith("Unnamed:"))
    # Wenn >50% der Spalten unnamed sind → erste Zeile als Header verwenden
    if unnamed > len(df.columns) * 0.5:
        df.columns = df.iloc[0].astype(str).str.strip()
        df = df.iloc[1:].reset_index(drop=True)
        logger.info(f"Header-Reparatur: erste Zeile als Spaltennamen verwendet")
    return df


def _extract_customer_name(query: str) -> str | None:
    """Extrahiert einen Kundennamen aus der Query (nach typischen Einleitungsphrasen)."""
    import re as _re
    q = query.strip()

    # Alles nach typischen Trigger-Phrasen abschneiden
    trigger_patterns = [
        r"was haben wir\s+(?:über|zu|für|bei)?\s*(?:den kunden|die firma|dem kunden|den account)?\s*",
        r"was weißt du\s+(?:über|zu|für|bei)?\s*(?:den kunden|die firma)?\s*",
        r"informationen\s+(?:über|zu|für|bei)?\s*(?:den kunden|die firma)?\s*",
        r"alles\s+(?:über|zu|für|bei)?\s*(?:den kunden|die firma)?\s*",
        r"zeig(?:\s+mir)?\s+(?:alles\s+)?(?:über|zu|für|bei)?\s*(?:den kunden|die firma)?\s*",
        r"(?:über den kunden|über die firma|über den account)\s+",
        r"(?:kunden?|account|firma)\s+",
    ]
    for pat in trigger_patterns:
        m = _re.search(pat, q, _re.IGNORECASE)
        if m:
            name = q[m.end():].strip().strip("?.,!\"'")
            # Führende Stoppwörter bereinigen
            for noise in ["den kunden", "die firma", "dem kunden", "den account",
                          "kunden", "firma", "account"]:
                if name.lower().startswith(noise):
                    name = name[len(noise):].strip()
            if len(name) > 2:
                return name
    return None


def _search_customer_across_files(name: str, dfs: dict, pd) -> list[dict]:
    """Sucht einen Kundennamen in ALLEN geladenen DataFrames über alle Name-Spalten."""
    name_lower = name.lower()
    # Auch Teilwörter matchen (z.B. "raiffeisen" findet "Raiffeisen Bank International AG")
    search_terms = [t.lower() for t in name_lower.split() if len(t) > 3]
    results = []

    for file_name, df in dfs.items():
        # Kandidaten-Spalten: Name, Customer, Account, Client, Firma, Kunde usw.
        name_cols = [c for c in df.columns
                     if any(kw in str(c).lower() for kw in
                            ["name", "customer", "account", "client", "kunde",
                             "firma", "company", "organization", "org"])]
        # Fallback: alle Object/String-Spalten durchsuchen
        if not name_cols:
            name_cols = [c for c in df.columns if df[c].dtype == object][:5]

        matched_rows = None
        matched_col = None
        for col in name_cols:
            series = df[col].astype(str).str.lower()
            # Alle Suchbegriffe müssen im Wert vorkommen
            mask = series.apply(lambda v: all(t in v for t in search_terms))
            if mask.any():
                matched_rows = df[mask]
                matched_col = col
                break

        if matched_rows is not None and len(matched_rows) > 0:
            results.append({
                "file": file_name,
                "column": matched_col,
                "rows": matched_rows,
                "count": len(matched_rows),
            })
            logger.info(f"Kunde '{name}' gefunden in {file_name}: {len(matched_rows)} Treffer (Spalte: {matched_col})")
        else:
            logger.debug(f"Kunde '{name}' nicht gefunden in {file_name}")

    return results


def query_structured(query: str) -> dict | None:
    """Beantwortet analytische Fragen direkt per pandas auf Excel/CSV-Dateien."""
    import pandas as pd

    excel_files = (
        list(Path(settings.docs_path).rglob("*.xlsx"))
        + list(Path(settings.docs_path).rglob("*.csv"))
    )
    if not excel_files:
        return None

    # DataFrames laden (Temp-Dateien wie ~$... überspringen, Header reparieren)
    dfs: dict[str, pd.DataFrame] = {}
    for f in excel_files:
        if f.name.startswith("~$"):
            continue
        try:
            df = _load_df_smart(f)
            dfs[f.name] = df
            logger.info(f"Geladen: {f.name} ({len(df)} Zeilen, {len(df.columns)} Spalten)")
        except Exception as e:
            logger.warning(f"Konnte {f.name} nicht laden: {e}")

    if not dfs:
        return None

    # ── Meta-Fragen über das System selbst ──────────────────────────────────
    q_meta = query.lower()
    is_file_meta = any(kw in q_meta for kw in [
        "datei", "dateien", "file ", "files", "eingelesen", "indexiert",
        "geladen", "dokumente", "quellen", "welche excel", "welche csv",
        "welche dateien", "was hast du", "was wurde",
    ])
    if is_file_meta:
        lines = [f"| {name} | {len(df):,} Zeilen | {len(df.columns)} Spalten |"
                 for name, df in dfs.items()]
        table = ("| Datei | Zeilen | Spalten |\n"
                 "| --- | --- | --- |\n" +
                 "\n".join(lines))
        return {
            "answer": f"**{len(dfs)} Excel/CSV-Dateien** aus `{settings.docs_path}` geladen:\n\n{table}",
            "sources": [],
            "query_type": "structured",
        }

    # ── Cross-File Kundensuche ───────────────────────────────────────────────
    q_low = query.lower()
    is_customer_search = any(p in q_low for p in [
        "was haben wir", "was weißt du", "informationen über", "alles über",
        "über den kunden", "über die firma", "über den account",
        "zeig mir alles", "zeig alles",
    ])
    customer_name = _extract_customer_name(query) if is_customer_search else None
    if customer_name:
        hits = _search_customer_across_files(customer_name, dfs, pd)
        if hits:
            sections: list[str] = [f'## Suchergebnisse fuer "{customer_name}"\n']
            total = 0
            for hit in hits:
                total += hit["count"]
                sections.append(f"### 📄 {hit['file']} — {hit['count']} Treffer\n")
                sections.append(_to_markdown_table(hit["rows"]) + "\n")
            sections.append(f"\n_Insgesamt {total} Treffer in {len(hits)} Datei(en)_")
            return {
                "answer": "\n".join(sections),
                "sources": [{"file_name": h["file"], "file_path": "", "score": 100.0,
                             "excerpt": f"{h['count']} Treffer"} for h in hits],
                "query_type": "structured",
            }
        else:
            return {
                "answer": f"Keine Einträge für **{customer_name}** in den {len(dfs)} Excel-Dateien gefunden.",
                "sources": [],
                "query_type": "structured",
            }

    # Passendste Datei anhand des Query-Inhalts wählen
    q = query.lower()
    main_name = list(dfs.keys())[0]  # Fallback: erste Datei
    for name in dfs:
        stem_words = name.lower().replace("_", " ").replace("-", " ").replace(".xlsx", "").replace(".csv", "").split()
        if any(word in q for word in stem_words if len(word) > 3):
            main_name = name
            break
    main_df = dfs[main_name]
    logger.info(f"Verwende Datei für Query: {main_name}")

    # Zuerst Template-basierte Auswertung versuchen (schnell + zuverlässig)
    try:
        template_result = _apply_query_template(query, main_df.copy(), pd)
        if template_result is not None:
            if hasattr(template_result, "to_string"):
                count = len(template_result)
                table = _to_markdown_table(template_result)
                answer = table + f"\n\n_{count} Ergebnis(se) aus **{main_name}**_"
            else:
                answer = str(template_result)
            logger.info(f"Template-Query erfolgreich: {len(template_result) if hasattr(template_result, '__len__') else answer[:50]}")
            return {
                "answer": answer,
                "sources": [{"file_name": n, "file_path": str(list(Path(settings.docs_path).rglob(n))[0]),
                             "score": 100.0, "excerpt": f"Strukturierte Abfrage auf {n}"}
                            for n in dfs],
                "query_type": "structured",
            }
    except Exception as e:
        logger.warning(f"Template-Query fehlgeschlagen ({e}), versuche LLM-Generierung")

    cols = list(main_df.columns)
    sample_rows = main_df.head(3).to_string(index=False)

    prompt = (
        f"Du bist ein Python/pandas-Experte. Der DataFrame `df` hat {len(main_df)} Zeilen.\n\n"
        f"Spalten: {cols}\n\n"
        f"Beispielzeilen:\n{sample_rows}\n\n"
        f"Aufgabe: {query}\n\n"
        "Regeln:\n"
        "- Variable `df` ist der DataFrame\n"
        "- Datumsspalten konvertieren: df['End date'] = pd.to_datetime(df['End date'], errors='coerce')\n"
        "- Ergebnis MUSS in Variable `result` gespeichert werden (DataFrame oder String)\n"
        "- KEIN def, KEINE Funktionen, KEIN import, KEIN print()\n"
        "- Nur direkter Code, keine Erklärung, keine Kommentare\n\n"
        "Beispiel (genau so schreiben):\n"
        "df['End date'] = pd.to_datetime(df['End date'], errors='coerce')\n"
        "today = pd.Timestamp.today()\n"
        "result = df[(df['End date'] >= today) & (df['End date'] <= today + pd.Timedelta(days=90))]\n\n"
        "Code:"
    )

    code_raw = generate(prompt).strip()
    # Markdown-Fences entfernen
    if "```" in code_raw:
        lines = code_raw.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        code_raw = "\n".join(lines).strip()
    # Falls LLM trotzdem eine Funktion generiert: Funktionsaufruf anhängen
    if re.search(r"^def\s+(\w+)\s*\(", code_raw, re.MULTILINE):
        func_name = re.search(r"^def\s+(\w+)\s*\(", code_raw, re.MULTILINE).group(1)
        code_raw += f"\nresult = {func_name}(df)"
        logger.info(f"Funktionsdefinition erkannt, Aufruf angehängt: {func_name}(df)")

    logger.info(f"Generated pandas code:\n{code_raw}")

    try:
        import pandas as pd
        import datetime
        local_vars: dict = {"df": main_df.copy(), "pd": pd, "result": None}
        exec(code_raw, {"pd": pd, "datetime": datetime,  # type: ignore
                        "__builtins__": __builtins__}, local_vars)
        result = local_vars.get("result")

        if result is None:
            return None

        if hasattr(result, "to_string"):  # DataFrame
            row_count = len(result)
            table = _to_markdown_table(result)
            answer = table + f"\n\n_{row_count} Ergebnis(se)_"
        else:
            answer = str(result)

        return {
            "answer": answer,
            "sources": [{"file_name": n, "file_path": str(list(Path(settings.docs_path).rglob(n))[0]),
                         "score": 100.0, "excerpt": f"Strukturierte Abfrage auf {n}"}
                        for n in dfs],
            "query_type": "structured",
        }

    except Exception as e:
        logger.warning(f"Structured query fehlgeschlagen ({e}), falle zurück auf RAG")
        return None


# ─── Kern-Funktionen ───────────────────────────────────────────────────────

def build_index():
    """Verbindungstest zu ChromaDB beim Start."""
    try:
        col = get_collection()
        logger.info(f"ChromaDB verbunden – Collection '{settings.chroma_collection}', {col.count()} Chunks.")
    except Exception as e:
        logger.warning(f"ChromaDB noch nicht erreichbar: {e}")


def search(query: str, top_k: int = 5) -> dict:
    # Analytische Fragen → direkt per pandas beantworten
    if is_analytical_query(query):
        result = query_structured(query)
        if result:
            return result

    # Semantische Suche → ChromaDB RAG
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return {"answer": "Noch keine Dokumente indexiert.", "sources": []}

    query_embedding = embed(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return {"answer": "Keine relevanten Dokumente gefunden.", "sources": []}

    context = "\n\n---\n\n".join(
        f"[{m.get('file_name', 'unknown')}]\n{d}" for d, m in zip(docs, metas)
    )
    prompt = (
        "Du bist ein hilfreicher Sales-Assistent. Beantworte die folgende Frage "
        "ausschließlich auf Basis der bereitgestellten Dokumente. "
        "Antworte auf Deutsch, präzise und strukturiert.\n\n"
        f"Dokumente:\n{context}\n\n"
        f"Frage: {query}\n\nAntwort:"
    )
    answer = generate(prompt)

    sources = [
        {
            "file_name": m.get("file_name", "unknown"),
            "file_path": m.get("file_path", ""),
            "score": round((1 - d) * 100, 1),  # 0-100%, höher = relevanter
            "excerpt": doc[:300],
        }
        for doc, m, d in zip(docs, metas, distances)
    ]
    return {"answer": answer, "sources": sources}


def _ingest_file(file_path: str, collection) -> int:
    text = parse_document(file_path)
    if not text.strip():
        logger.warning(f"Kein Text extrahiert aus {file_path}")
        return 0

    file_name = Path(file_path).name
    chunks = chunk_text(text)

    # Alte Chunks löschen (für Re-Indexierung)
    existing = collection.get(where={"file_name": {"$eq": file_name}})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        logger.info(f"{len(existing['ids'])} alte Chunks gelöscht für {file_name}")

    ids, embeddings, documents, metadatas = [], [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{file_path}:{i}:{chunk[:50]}".encode()).hexdigest()
        ids.append(chunk_id)
        embeddings.append(embed(chunk))
        documents.append(chunk)
        metadatas.append({"file_name": file_name, "file_path": file_path, "chunk_index": i})

    if ids:
        batch_size = 50
        for i in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
            )
        logger.info(f"{len(ids)} Chunks indexiert für {file_name}")

    return len(ids)


def ingest_documents(path: str | None = None) -> dict:
    docs_path = path or settings.docs_path
    logger.info(f"Bulk-Ingestion aus: {docs_path}")

    collection = get_collection()
    indexed = 0
    source_names: set[str] = set()

    for file_path in Path(docs_path).rglob("*"):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            chunks = _ingest_file(str(file_path), collection)
            if chunks > 0:
                source_names.add(file_path.name)
                indexed += 1
        except Exception as e:
            logger.error(f"Fehler bei {file_path}: {e}")

    logger.info(f"{indexed} Dateien indexiert")
    return {"indexed": indexed, "sources": list(source_names)}


def ingest_single_file(file_path: str) -> dict:
    logger.info(f"Single-file Ingestion: {file_path}")
    collection = get_collection()
    chunks = _ingest_file(file_path, collection)
    return {"chunks": chunks, "file": file_path}


def list_sources() -> list[dict]:
    collection = get_collection()
    results = collection.get(include=["metadatas"])

    sources: dict[str, dict] = {}
    for meta in results["metadatas"]:
        fname = meta.get("file_name", "unknown")
        if fname not in sources:
            sources[fname] = {
                "file_name": fname,
                "file_path": meta.get("file_path", ""),
                "chunks": 0,
            }
        sources[fname]["chunks"] += 1

    return list(sources.values())
