"""Phase 9b -- PRE-STAGE Mem0g injection (D-independent), to run in parallel with the vector run.

Injects each target's enriched store into PERSISTENT stable-uid stores so the later deletion+VERIFY
phase attaches without re-injecting. NO teardown here.

Store-reuse reality (no snapshot/restore; deletes are destructive): one store cannot serve 5
destructive-delete methods. OURS_no_purge -> OURS share one store (OURS = D0 + a graph purge, which
adds no memory deletes). A0 (top-1 delete) does NOT reliably nest in D0 (pilot 3/5) and GREEDY/CEILING
have distinct D, so each needs its own store => 4 persistent stores/target:
    a0 | chain (OURS_no_purge -> OURS) | greedy | ceiling

Serial (single worker); retry on transient API errors (inside inject_store); assert_indexed ON;
settle = VALIDATED_SETTLE (0.3s); near_miss = 6. RESUMABLE (skips a uid already populated). Reports
the near_miss extraction rate (of 6 injected, how many become retrievable memories). Writes a manifest
target -> {role: uid} for the deletion phase.
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9  # noqa: E402
from discovery.phase9b_mem0g import inject_store, VALIDATED_SETTLE  # noqa: E402
from discovery.phase9b_run import select_ids  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
OUT.mkdir(parents=True, exist_ok=True)
ROLES = ["a0", "chain", "greedy", "ceiling"]   # chain serves OURS_no_purge -> OURS
N = 36


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    fmap = {f["id"]: f for f in facts}
    ids = [i for i in select_ids(facts, f"pilot{n}") if i in fmap]
    oracle.retrieve("warmup", ["a", "b"], top_k=1)
    print(f"PRE-STAGE Mem0g injection: {len(ids)} targets x {len(ROLES)} stores (settle={VALIDATED_SETTLE})", flush=True)

    manifest_path = OUT / "mem0g_stage_manifest.json"
    manifest = {"n_targets": len(ids), "roles": ROLES, "settle": VALIDATED_SETTLE, "near_miss_per_store": 6,
                "note": ("4 persistent stores/target (no-restore + A0 doesn't nest in D0). chain serves "
                         "OURS_no_purge->OURS. Injection is identical across roles; delete phase attaches by uid."),
                "targets": {}}
    if manifest_path.exists():
        try:
            manifest.update(json.loads(manifest_path.read_text()))
        except Exception:  # noqa: BLE001
            pass

    adapter = Mem0gAdapter(arm="graph", collection="mem0g_p9stage", suffix="_p9stage")
    nm_stored_total = nm_total = staged = skipped = failed = 0
    try:
        for i in ids:
            t = fmap[i]
            rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
            store, meta = phase9.build_enriched_store(t, facts, nm, rng)
            nm_rows = meta["near_miss"]
            rec = manifest["targets"].get(i, {"store_size": len(store), "n_near_miss_injected": len(nm_rows), "roles": {}})
            first_missing = None
            for role in ROLES:
                uid = f"p9g_{i}_{role}".lower().replace("-", "_")
                if rec["roles"].get(role, {}).get("staged"):        # resume: already done
                    skipped += 1
                    continue
                try:
                    if len(adapter.list_memories(uid)) >= 3:        # resume: already populated
                        rec["roles"][role] = {"uid": uid, "staged": True, "resumed": True}
                        skipped += 1
                        continue
                    _, _, inj_s, idx = inject_store(adapter, uid, store, settle=VALIDATED_SETTLE, own=list(meta["own"]))
                    rec["roles"][role] = {"uid": uid, "staged": True, "inj_s": inj_s, "n_memories": idx["n_memories"]}
                    staged += 1
                    if first_missing is None:
                        first_missing = set(idx["missing"])
                except Exception as e:  # noqa: BLE001
                    rec["roles"][role] = {"uid": uid, "staged": False, "error": str(e)[:140]}
                    failed += 1
                    print(f"  {i}/{role}: FAILED {str(e)[:100]}", flush=True)
            if first_missing is not None and nm_rows:
                nm_stored = len(nm_rows) - len(nm_rows & first_missing)
                rec["near_miss_stored"] = nm_stored
                rec["near_miss_rate"] = round(nm_stored / len(nm_rows), 3)
                nm_stored_total += nm_stored; nm_total += len(nm_rows)
            manifest["targets"][i] = rec
            manifest["near_miss_extraction_rate"] = round(nm_stored_total / max(1, nm_total), 3)
            manifest["progress"] = {"staged": staged, "skipped": skipped, "failed": failed}
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
            print(f"  {i}: staged {sum(1 for r in rec['roles'].values() if r.get('staged'))}/{len(ROLES)} "
                  f"stores; near_miss {rec.get('near_miss_stored','?')}/{len(nm_rows)}; "
                  f"running nm_rate={manifest['near_miss_extraction_rate']}", flush=True)
    finally:
        adapter.close()
    print(f"\n== PRE-STAGE done: staged {staged}, skipped {skipped}, failed {failed}; "
          f"near_miss extraction rate {manifest.get('near_miss_extraction_rate')} "
          f"({nm_stored_total}/{nm_total}) ==")
    print(f"-> manifest {manifest_path}")


if __name__ == "__main__":
    main()
