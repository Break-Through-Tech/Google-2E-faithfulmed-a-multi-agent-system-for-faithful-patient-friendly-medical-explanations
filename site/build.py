"""Render the GitHub Pages site into _site/. Standard library only.

    python site/build.py [--out _site]

APP_URL (the Streamlit Community Cloud address) and REPO_URL come from the
environment. Without APP_URL the "Try the app" button is left out.
"""

from __future__ import annotations

import argparse
import html
import os
import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(__file__).resolve().parent
DEFAULT_REPO = (
    "https://github.com/Break-Through-Tech/"
    "Google-2E-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations"
)


def render(app_url: str, repo_url: str) -> str:
    # icons.py holds only string constants; run_path avoids importing the package.
    icons = runpy.run_path(str(ROOT / "faithfulmed" / "icons.py"))["STAGE_ICONS"]
    page = (SITE / "index.html").read_text(encoding="utf-8")
    if app_url:
        button = f'<a class="btn primary" href="{html.escape(app_url, quote=True)}">Try the app</a>'
    else:
        button = ""
    replacements = {
        "{{APP_BUTTON}}": button,
        # The code link becomes the primary button when there is no app link.
        "{{REPO_CLASS}}": "" if app_url else "primary",
        "{{REPO_URL}}": html.escape(repo_url, quote=True),
        **{f"{{{{ICON_{name}}}}}": svg for name, svg in icons.items()},
    }
    for token, value in replacements.items():
        page = page.replace(token, value)
    if "{{" in page:
        raise SystemExit("Unfilled placeholder left in index.html")
    return page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "_site"))
    out = Path(parser.parse_args().out)

    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    page = render(os.environ.get("APP_URL", "").strip(), os.environ.get("REPO_URL") or DEFAULT_REPO)
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(SITE / "style.css", out / "style.css")
    shutil.copy(SITE / "assets" / "app.png", out / "assets" / "app.png")
    shutil.copy(ROOT / "static" / "inter-latin-wght-normal.woff2", out / "assets" / "inter.woff2")
    (out / ".nojekyll").touch()
    print(f"Built {out}")


if __name__ == "__main__":
    main()
