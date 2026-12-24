"""Does this installation use FAISS? (read once, at import)

USE_FAISS is True only when FAISS 1.8.0 with GPU support is importable and the CUDA libraries of compatibility order lie
next to the engine. Canonical order does not need FAISS, because its output depends on the queries, the vectors and K
alone. SPICA_FAISS=off turns FAISS off, and SPICA_FAISS=require raises an error if it is missing."""
import os

MODE = os.environ.get("SPICA_FAISS", "auto")
if MODE not in ("auto", "off", "require"):
    raise ValueError(f"SPICA_FAISS={MODE!r}: expected auto, off or require")
_ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBS = ("twinflat/libtdtr.so", "tieemu/libtieemu.so", "tieemu/libtieemu_l2.so")
REASON = None


def _faiss():
    global REASON
    if MODE == "off":
        REASON = "SPICA_FAISS=off"
        return False
    missing = [p for p in LIBS if not os.path.exists(os.path.join(_ENGINE, p))]
    if missing:
        REASON = "this installation has no compatibility libraries (" + ", ".join(missing) + ")"
        return False
    try:
        import faiss
    except Exception as e:  # noqa: BLE001
        REASON = f"FAISS cannot be imported ({type(e).__name__})"
        return False
    if faiss.__version__ != "1.8.0" or not hasattr(faiss, "StandardGpuResources"):
        REASON = f"FAISS {faiss.__version__} found, the GPU build of 1.8.0 is needed"
        return False
    return True


USE_FAISS = _faiss()
if MODE == "require" and not USE_FAISS:
    raise ImportError("SPICA_FAISS=require, but " + REASON)
