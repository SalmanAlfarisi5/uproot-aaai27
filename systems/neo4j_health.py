"""Fast health check for the two ISOLATED Neo4j instances (Zep 7687, Mem0g 7688).

Phase 7 runs this BEFORE it starts, so a reboot or session loss does not silently
break a cross-system run. Verifies: each instance is reachable + auth works, reports
node counts, and confirms the two resolve to DISTINCT URIs (isolation). Prints the
exact start command for any instance that is down.

Exit 0 = both healthy; 1 = a problem.  Run: <base venv>/bin/python systems/neo4j_health.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from neo4j import GraphDatabase  # noqa: E402

JDK = "~/neo4j-stack/jdk-21.0.11+10"
INSTANCES = [
    ("Zep/Graphiti", config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD,
     f"JAVA_HOME={JDK} ~/neo4j-stack/neo4j-community-5.26.0/bin/neo4j start"),
    ("Mem0g", config.MEM0G_NEO4J_URI, config.MEM0G_NEO4J_USER, config.MEM0G_NEO4J_PASSWORD,
     f"JAVA_HOME={JDK} ~/neo4j-stack/mem0g/neo4j-community-5.26.0/bin/neo4j start"),
]


def check() -> bool:
    ok = True
    uris = set()
    for name, uri, user, pw, start_cmd in INSTANCES:
        try:
            d = GraphDatabase.driver(uri, auth=(user, pw))
            d.verify_connectivity()
            with d.session() as s:
                nodes = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            d.close()
            print(f"  [OK]   {name:14s} {uri}  nodes={nodes}")
            uris.add(uri)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [DOWN] {name:14s} {uri} -> {repr(e)[:90]}")
            print(f"         start: {start_cmd}")
    if ok and len(uris) < len(INSTANCES):
        print("  [FAIL] instances share a URI -> NOT isolated")
        ok = False
    return ok


if __name__ == "__main__":
    print("Neo4j health check (two isolated instances):")
    sys.exit(0 if check() else 1)
