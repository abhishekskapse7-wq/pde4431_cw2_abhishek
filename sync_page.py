"""Copy robot.py into index.html so the page also works when opened by
double-clicking (browsers block fetch() on file:// pages).

Run this after every change to robot.py:   python sync_page.py
"""
from pathlib import Path

here = Path(__file__).parent
page = (here / "index.html").read_text(encoding="utf-8")
src = (here / "robot.py").read_text(encoding="utf-8")
start = '<script id="robot-py" type="text/plain">'
end = "</script><!-- /robot-py -->"
a = page.index(start) + len(start)
b = page.index(end)
assert "</script" not in src
(here / "index.html").write_text(page[:a] + "\n" + src + page[b:], encoding="utf-8")
print("index.html updated with the current robot.py")
