"""Record the exact interpreter + package versions used by each system arm.

Writes `data/results/v2/environment.json` (ground rule: every version and dependency
actually used per arm feeds the reproducibility checklist). Runs in the BASE venv and
subprocess-queries the isolated mem0g interpreter for its own versions.

Arms:
  mem0(2.0.7)          base venv, vector store                 (v1 base + primary system)
  zep/graphiti         base venv, graphiti-core + Neo4j
  letta                base venv, letta-client
  mem0-vector(0.1.118) mem0g venv, graph disabled              (version-matched control)
  mem0g(0.1.118)       mem0g venv, graph enabled (Neo4j)

Run:  <base venv>/bin/python systems/log_environment.py
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402


def _v(pkg: str):
    try:
        return md.version(pkg)
    except Exception:  # noqa: BLE001
        return None


def _base_versions() -> dict:
    pkgs = ["mem0ai", "chromadb", "sentence-transformers", "transformers", "torch",
            "spacy", "neo4j", "graphiti-core", "letta-client", "openai", "anthropic",
            "numpy", "scipy", "networkx", "rank-bm25", "python-sat", "faker"]
    return {"python": sys.version.split()[0], **{p: _v(p) for p in pkgs}}


def _mem0g_versions() -> dict:
    """Query the isolated mem0g interpreter for its own package versions."""
    code = (
        "import importlib.metadata as m, sys, json\n"
        "def v(p):\n"
        "    try: return m.version(p)\n"
        "    except Exception: return None\n"
        "pkgs=['mem0ai','chromadb','sentence-transformers','transformers','torch',"
        "'spacy','langchain-neo4j','neo4j','openai','rank-bm25']\n"
        "print(json.dumps({'python': sys.version.split()[0], **{p: v(p) for p in pkgs}}))\n"
    )
    try:
        out = subprocess.check_output([config.MEM0G_PYTHON, "-c", code],
                                      text=True, stderr=subprocess.DEVNULL, timeout=60)
        return json.loads(out.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def build() -> dict:
    base = _base_versions()
    mem0g = _mem0g_versions()
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "base_venv_python": config.MEM0G_PYTHON.replace("/mem0g/", "/myenv/"),
        "mem0g_venv_python": config.MEM0G_PYTHON,
        "neo4j": {"zep_graphiti_uri": config.NEO4J_URI, "mem0g_uri": config.MEM0G_NEO4J_URI},
        "notes": {
            "spacy": ("Absent in BOTH venvs; both mem0 versions run the non-spaCy fallback for "
                      "lemmatization/entity-extraction, so it is NOT a cross-arm confound. mem0 2.0.7 "
                      "ships the optional spaCy path (mem0/utils/spacy_models.py); installing spaCy would "
                      "ENABLE it and change behaviour, so we document rather than install. Any residual "
                      "version-code difference is captured by the full Mem0-vector(0.1.118) arm."),
            "embedder_parity": ("base vs mem0g all-MiniLM vectors are bit-identical (max abs diff 0, "
                                "cosine 1.0) despite differing transformers/torch; shared HF_HOME cache."),
        },
        "arms": {
            "mem0": {"venv": "base", "mem0ai": base.get("mem0ai"), "graph": False,
                     "role": "v1 base + Phase 5/6 primary system"},
            "zep_graphiti": {"venv": "base", "graphiti_core": base.get("graphiti-core"),
                             "neo4j_driver": base.get("neo4j")},
            "letta": {"venv": "base", "letta_client": base.get("letta-client")},
            "mem0_vector_0_1_118": {"venv": "mem0g", "mem0ai": mem0g.get("mem0ai"),
                                    "graph": False, "role": "version-matched control (GR2)"},
            "mem0g_0_1_118": {"venv": "mem0g", "mem0ai": mem0g.get("mem0ai"), "graph": True,
                              "langchain_neo4j": mem0g.get("langchain-neo4j"),
                              "neo4j_driver": mem0g.get("neo4j")},
        },
        "base_venv_packages": base,
        "mem0g_venv_packages": mem0g,
    }


def main() -> None:
    out_dir = config.RESULTS_DIR / "v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build()
    path = out_dir / "environment.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {path}")
    print(json.dumps(payload["arms"], indent=2))


if __name__ == "__main__":
    main()
