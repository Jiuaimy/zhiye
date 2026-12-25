import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

json_path = ROOT / Path(
    "knowledge/parsed/对象存储服务 OBS 常见问题/auto/"
    "对象存储服务 OBS 常见问题_content_list.json"
)

blocks = json.loads(json_path.read_text(encoding="utf-8"))

print(f"内容块总数：{len(blocks)}")

for index, block in enumerate(blocks[:10], start=1):
    print(f"\n第 {index} 个内容块")
    print(f"类型：{block['type']}")
    print(f"PDF 物理页码：{block['page_idx'] + 1}")
    print(json.dumps(block, ensure_ascii=False, indent=2))