"""测试事件的通用格式，资源检查前无需导入推理依赖。"""

import json
from pathlib import Path


def record(root: Path, event: str, **fields: object) -> None:
    line = json.dumps({"event": event, **fields}, ensure_ascii=False)
    with (root / "results.jsonl").open("a", encoding="utf-8") as stream:
        print(line, file=stream)
    print(line, flush=True)
