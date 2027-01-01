"""Build the delivered Korean report after actual closure fields are filled."""

from pathlib import Path
import argparse
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("--output", type=Path)
parser.add_argument("--figure", type=Path)
parser.add_argument("--build-dir", type=Path, default=Path("tmp/pdfs/158"))
args = parser.parse_args()
source = args.source.resolve()
out = (args.output or source.with_suffix(".pdf")).resolve()
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
text = source.read_text()
if "{{" in text:
    raise ValueError("unresolved observed-result placeholders remain")
text = text.replace("lang: ko-KR\n", 'toc-title: "목차"\n')


def break_hash(match):
    value = match.group(1)
    return (
        r"\texttt{"
        + r"}\allowbreak\texttt{".join(
            value[i : i + 16] for i in range(0, len(value), 16)
        )
        + "}"
    )


text = re.sub(r"`([0-9a-f]{64})`", break_hash, text)
if args.figure:
    text = text.replace(
        "(Quartz_Origin158_results.png)",
        "(" + str(args.figure.resolve()) + "){width=100%}",
    )
else:
    text = text.replace(
        "(Quartz_Origin158_results.png)",
        "(" + str(source.with_name("Quartz_Origin158_results.png")) + "){width=100%}",
    )
header = build / "header158.tex"
header.write_text(r"""\setlength{\emergencystretch}{3em}
\usepackage{xurl}
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{commandchars=\\\{\},breaklines,breakanywhere,fontsize=\scriptsize}
""")
render = build / "report158_build.md"
render.write_text(text)
cmd = [
    "pandoc",
    str(render),
    "-o",
    str(out),
    "--pdf-engine=tectonic",
    "-H",
    str(header),
    "-V",
    "mainfont=DejaVu Serif",
    "-V",
    "CJKmainfont=Noto Serif CJK KR",
    "-V",
    "sansfont=DejaVu Sans",
    "-V",
    "monofont=DejaVu Sans Mono",
    "-V",
    "geometry:margin=18mm",
    "-V",
    "papersize=a4",
    "-V",
    "fontsize=10pt",
    "-V",
    "colorlinks=true",
    "-V",
    "linkcolor=teal",
    "-V",
    "urlcolor=teal",
    "--toc",
    "--toc-depth=2",
]
run = subprocess.run(cmd, capture_output=True, text=True)
(build / "report158_build.log").write_text(run.stdout + "\n" + run.stderr)
if run.returncode:
    raise RuntimeError(run.stderr)
print(str(out), out.stat().st_size)
