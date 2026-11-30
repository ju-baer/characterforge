import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_valid_and_code_compiles():
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "make_notebook.py")], cwd=ROOT)
    nb = json.loads((ROOT / "notebooks" / "characterforge.ipynb").read_text())
    assert nb["nbformat"] == 4 and len(nb["cells"]) > 20
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "\n".join("pass" if l.startswith("!") else l for l in "".join(c["source"]).splitlines())
            ast.parse(src)


def _stub_modal(monkeypatch):
    """Minimal fake `modal` so modal_app can be imported without the package or network."""
    import types

    class Chain:
        def __getattr__(self, name):
            return lambda *a, **k: self

    class App:
        def __init__(self, *a, **k): pass
        def function(self, *a, **k): return lambda f: f

    m = types.ModuleType("modal")
    m.App = App
    m.Volume = types.SimpleNamespace(from_name=lambda *a, **k: object())
    m.Image = types.SimpleNamespace(debian_slim=lambda *a, **k: Chain())
    m.Retries = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "modal", m)
    sys.modules.pop("cforge.modal_app", None)


def test_every_notebook_symbol_exists(monkeypatch):
    """Names the notebook pulls from modal_app must exist (catches rename drift)."""
    _stub_modal(monkeypatch)
    from cforge import modal_app as M
    for fn in ("train_fn", "merge_fn", "eval_gen_fn", "judge_fn", "build_tables_fn", "status_fn", "prepare_eval_fn",
               "make_preserve_fn", "expand_fn", "filter_fn", "proxies_fn", "label_items_fn"):
        assert callable(getattr(M, fn)), fn
    sys.modules.pop("cforge.modal_app", None)
