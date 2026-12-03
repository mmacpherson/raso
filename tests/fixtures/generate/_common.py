"""Shared JSON writer for the Python fixture generators."""

import datetime
import json
import pathlib

FIXTURES = pathlib.Path(__file__).resolve().parent.parent


def write(relative, generator, packages, payload):
    """Write one fixture; keep the old date when nothing else changed."""
    path = FIXTURES / relative
    record = {
        "generator": f"tests/fixtures/generate/{generator}",
        "packages": packages,
        "generated": datetime.date.today().isoformat(),
        **payload,
    }
    if path.exists():
        old = json.loads(path.read_text())
        if {**old, "generated": None} == {**record, "generated": None}:
            record["generated"] = old["generated"]

    def encode(value: object) -> str:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    body = ",\n".join(
        f" {json.dumps(key)}: {encode(value)}" for key, value in record.items()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{\n" + body + "\n}\n")
    print(path.relative_to(FIXTURES), path.stat().st_size)
