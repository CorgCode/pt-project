"""One spawned SHAP process with its own verified model and bounded admission.

Only CSV, host IDs, progress and JSON results cross the pipe; the predict
adapter and its mutable caches never leave the API process.
"""
import asyncio
import importlib
import logging
import multiprocessing
import os
import threading
from pathlib import Path


log = logging.getLogger(__name__)


def _serve(connection, module, directory, version, digest):
    try:
        # Set limits before importing numerical libraries in this fresh process.
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        if hasattr(os, "nice"):
            try:
                os.nice(10)
            except OSError:
                log.warning("Cannot lower SHAP worker scheduling priority")
        from .service import verified_artifacts
        artifacts = verified_artifacts(Path(directory), version, digest)
        adapter = importlib.import_module(module).load(artifacts, version)
        if adapter.metadata.get("model_version") != version:
            raise ValueError("SHAP adapter version mismatch")
        while True:
            csv, first, second, grouping = connection.recv()
            try:
                prepared = adapter.preprocess(csv)
                if len(prepared[1]) < 3 or not {first, second} <= set(prepared[1]):
                    raise ValueError("Unknown host")
            except (ValueError, KeyError, TypeError, OverflowError):
                connection.send(("invalid", None))
                continue
            def progress(done, total):
                connection.send(("progress", (done, total)))
            try:
                result = adapter.explain_pair(prepared, first, second, progress, grouping=grouping)
                connection.send(("complete", result))
            except Exception:
                log.exception("SHAP calculation failed")
                connection.send(("failed", None))
    except EOFError:
        pass
    except Exception:
        log.exception("SHAP worker failed")
    finally:
        connection.close()


class ExplanationWorker:
    def __init__(self, module, directory, version, digest):
        self.configuration = module, directory, version, digest
        self.process = None
        self.connection = None
        self.busy = False
        self.lifecycle = threading.RLock()

    def _start(self):
        with self.lifecycle:
            self._start_locked()

    def _start_locked(self):
        if self.process is not None and self.process.is_alive():
            return
        self.close()
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, *self.configuration), daemon=True,
                                       name="codebook-shap")
        try:
            self.process.start()
        except BaseException:
            parent.close()
            child.close()
            self.process.close()
            self.process = None
            raise
        child.close()
        self.connection = parent

    async def compute(self, csv, first, second, progress, grouping="protocol"):
        # The API reserves busy synchronously before scheduling this coroutine.
        await asyncio.to_thread(self._start)
        await asyncio.to_thread(self.connection.send, (csv, first, second, grouping))
        while True:
            kind, value = await asyncio.to_thread(self.connection.recv)
            if kind == "progress":
                progress(*value)
            elif kind == "complete":
                return value
            elif kind == "invalid":
                raise ValueError("Invalid model observation or host pair")
            else:
                raise RuntimeError("The model explanation could not be calculated")

    def close(self):
        with self.lifecycle:
            self._close_locked()

    def _close_locked(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=5)
            self.process.close()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
