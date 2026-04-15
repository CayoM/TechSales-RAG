import time
import logging
import os
from pathlib import Path
from watchdog.observers.polling import PollingObserver as Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent

from rag_engine import ingest_single_file
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [watcher] %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md", ".txt"}
# Excel/CSV werden nicht in ChromaDB indexiert – direkte pandas-Abfrage via rag_engine

# Kurze Entprell-Wartezeit: verhindert Doppel-Indexierung bei Save-Events
DEBOUNCE_SECONDS = 3.0


class DocHandler(FileSystemEventHandler):
    def __init__(self):
        self._pending: dict[str, float] = {}

    def _is_supported(self, path: str) -> bool:
        return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS

    def on_created(self, event):
        if not event.is_directory and self._is_supported(event.src_path):
            self._pending[event.src_path] = time.time()
            logger.info(f"Neue Datei erkannt: {event.src_path}")

    def on_modified(self, event):
        if not event.is_directory and self._is_supported(event.src_path):
            self._pending[event.src_path] = time.time()
            logger.info(f"Datei geändert: {event.src_path}")

    def flush_pending(self):
        now = time.time()
        ready = [p for p, t in self._pending.items() if now - t >= DEBOUNCE_SECONDS]
        for path in ready:
            del self._pending[path]
            try:
                logger.info(f"Indexiere: {path}")
                result = ingest_single_file(path)
                logger.info(f"Fertig: {path} → {result['chunks']} Chunks")
            except Exception as e:
                logger.error(f"Fehler bei {path}: {e}")


def run():
    docs_path = settings.docs_path
    logger.info(f"Watching: {docs_path}")

    handler = DocHandler()
    observer = Observer()
    observer.schedule(handler, docs_path, recursive=True)
    observer.start()

    try:
        while True:
            handler.flush_pending()
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    run()
