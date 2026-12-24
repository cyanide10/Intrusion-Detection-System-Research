"""Build the self-contained demo page demo/IDS_XAI_Demo.html.

Refreshes demo/data/research_results.json from the frozen study outputs, then
embeds it (and demo/data/live_results.json, if a live run exists) into the
page template. The result opens offline in any browser.
"""
from datetime import datetime
from pathlib import Path
import re
import runpy
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def check_script(page: str) -> None:
    """Refuse to write a page whose script does not parse (skipped without Node)."""
    node = shutil.which("node")
    if not node:
        return
    script = re.search(r"<script>(.*)</script>", page, re.S)[1]
    result = subprocess.run([node, "--check", "-"], input=script, text=True, encoding="utf-8", capture_output=True)
    if result.returncode:
        raise SystemExit(f"Page script has a syntax error; page not written.\n{result.stderr}")


def main() -> None:
    runpy.run_path(str(HERE / "extract_research_results.py"), run_name="__main__")
    research = (HERE / "data" / "research_results.json").read_text(encoding="utf-8")
    live_path = HERE / "data" / "live_results.json"
    live = live_path.read_text(encoding="utf-8") if live_path.exists() else "null"
    page = (HERE / "template.html").read_text(encoding="utf-8")
    # "</" inside JSON could close the script tag; escape it.
    page = (page.replace("/*__RESEARCH__*/null", research.replace("</", "<\\/"))
                .replace("/*__LIVE__*/null", live.replace("</", "<\\/"))
                .replace("/*__BUILT__*/", datetime.now().strftime("%Y-%m-%d %H:%M")))
    check_script(page)
    out = HERE / "IDS_XAI_Demo.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size/1024:.0f} KB); live run included: {live_path.exists()}")


if __name__ == "__main__":
    main()
