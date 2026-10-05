"""Re-applies stored edit lists with strict/lenient matching (no model calls). Writes runs/A_<tag>_strict.jsonl? no: rewrites output in place with lenient apply, keeps strict output in output_strict."""
import json, sys
from pathlib import Path
from cleanup import apply_edits
for p in sys.argv[1:]:
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        if r.get("edits") is not None:
            r["output_strict"], _ = apply_edits(r["input"], r["edits"], lenient=False)
            r["output"], r["applied"] = apply_edits(r["input"], r["edits"], lenient=True)
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
