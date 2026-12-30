"""Build the course: every chapter file becomes a notebook with gaps and a web page.

    python tools/build.py OUT [--quarto PATH]        test, then build everything into OUT/site

A chapter is a Python file, cut into cells by lines that start with "# %%":

    # %% [markdown]        text
    # %%                   code
    # %% setup             the shared setup, chapters/_setup.py
    # %% figure CAPTION    code that the web page folds away; the caption gets a number
    # %% exercise          code with a gap:  # GAP / #~ line for the reader / # SOLUTION / ... / # END
    # %% check             the test of the exercise before it; must fail on the gap and pass on the solution
    # %% hint              folded text after a check; the solution is added below it
    # %% answer TITLE      folded text
    # %% deeper TITLE      folded text
"""
import argparse, copy, hashlib, inspect, json, linecache, os, re, shutil, subprocess, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_raw_cell

ROOT = Path(__file__).resolve().parent.parent
PARTS = ["Foundations", "Making physics differentiable", "Using gradients", "Sparsity and scale", "Extended cases"]
TEXT = {"[markdown]", "hint", "answer", "deeper"}


def read(path):
    head, *blocks = re.split(r"^# %%", path.read_text(), flags=re.M)
    info = dict(re.findall(r"^# (\w+): (.*)$", head, flags=re.M))
    cells = []
    for block in blocks:
        first, _, body = block.partition("\n")
        kind, _, title = first.strip().partition(" ")
        if kind in TEXT:
            body = re.sub(r"^# ?", "", body, flags=re.M)
        if kind == "setup":
            body = (ROOT / "chapters/_setup.py").read_text()
        cells.append((kind or "code", title, body.strip("\n")))
    return info, cells


def split_gap(source):
    """The exercise with the gap, the exercise with the solution, and the solution alone."""
    pattern = r"^[ ]*# GAP\n(.*?)^[ ]*# SOLUTION\n(.*?)^[ ]*# END[ ]*(?:\n|$)"
    if not re.search(pattern, source, flags=re.M | re.S):
        raise SystemExit("exercise without # GAP, # SOLUTION, # END:\n" + source)
    gap = re.sub(pattern, lambda m: re.sub(r"#~ (.*)", r"\1   # fill in", m[1]), source, flags=re.M | re.S)
    full = re.sub(pattern, lambda m: m[2], source, flags=re.M | re.S)
    alone = "\n".join(m[1].rstrip() for m in re.finditer(r"# SOLUTION\n(.*?)^[ ]*# END", source, flags=re.M | re.S))
    lines = alone.split("\n")
    margin = min(len(l) - len(l.lstrip()) for l in lines if l.strip())
    return gap.rstrip(), full.rstrip(), "\n".join(l[margin:] for l in lines)


def test(path):
    """Run the chapter; in front of each exercise, make sure that its check rejects the gap."""
    import matplotlib
    matplotlib.use("Agg")
    os.environ["PLOTLY_RENDERER"] = "json"
    _, cells = read(path)
    space, waiting = {}, None
    import contextlib, io
    for kind, _, body in cells:
        if kind in TEXT:
            continue
        if kind == "exercise":
            gap, body, _ = split_gap(body)
            waiting = gap
        if kind == "check":
            assert waiting is not None, "a check without an exercise"
            trial = dict(space)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(waiting, trial)
                    exec(body, trial)
            except Exception:
                waiting = None
            else:
                raise SystemExit(f"{path.name}: this check passes although the gap is not filled in:\n{body}")
        if kind != "figure":                                    # figures run once, when the page is made
            name = f"{path.name}:{len(linecache.cache)}:{kind}"
            linecache.cache[name] = len(body), None, body.splitlines(True), name     # Warp reads the source
            exec(compile(body, name, "exec"), space)
    assert waiting is None, "an exercise without a check"
    print(f"{path.name}: solutions pass, gaps fail")


def fold(title, body, web, kind="tip"):
    if web:
        return f'::: {{.callout-{kind} collapse="true" title="{title}"}}\n{body}\n:::'
    return f"<details>\n<summary><b>{title}</b></summary>\n\n{body}\n\n</details>"


def exercise_box(text, web):
    def box(m):
        if web:
            return f'::: {{.exercise}}\n**{m[1]}**\n\n{m[2]}\n:::'
        return f"### {m[1]}\n\n{m[2]}"
    if not web:
        text = re.sub(r"^::: warning\n(.*?)^:::$", r"> **Careful:** \1", text, flags=re.M | re.S)
    text = re.sub(r"^::: exercise (.*?)\n(.*?)^:::$", box, text, flags=re.M | re.S)
    return text if not web else text.replace("::: warning", '::: {.callout-warning title="Careful"}')


def notebook(info, cells, web, run=None):
    """The reader's notebook, or with web=True the page (outputs come from the executed notebook `run`)."""
    out, solution, outputs, figures = [], None, iter(run.cells if run else []), 0
    text = lambda s: out.append(new_markdown_cell(s))

    def close():
        nonlocal solution
        if solution:
            text(fold("Solution", f"```python\n{solution}\n```", web, "note"))
        solution = None

    if web:
        out.append(new_raw_cell("---\n" + yaml.safe_dump({"title": f"{info['number']}. {info['title']}", "subtitle": info["summary"]}) + "---"))
        text(f'::: {{.facts}}\n**Time:** {info["time"]}  \n**Before this:** {info["needs"]}  \n**Runs on:** {info["hardware"]}\n:::')
        text(info["links"])
    else:
        text(f"# {info['number']}. {info['title']}\n\n*{info['summary']}*\n\n"
             f"**Time:** {info['time']} · **Before this:** {info['needs']} · **Runs on:** {info['hardware']}\n\n"
             "Run the cells from top to bottom. Where you see `...   # fill in`, replace the dots. "
             "The cell below each exercise tells you whether it is right.")
    for kind, title, body in cells:
        if kind not in ("hint", "check"):
            close()
        if not web and kind in TEXT:                            # a copy in Google Drive has no neighbours
            body = re.sub(r"\]\((\d\d_\w+)\.ipynb\)", rf"]({info['site']}\1.html)", body)
        if kind == "[markdown]":
            text(exercise_box(body, web))
        elif kind == "hint":
            text(fold("Hint", body, web))
            close()
        elif kind in ("answer", "deeper"):
            text(fold(title, body, web, "note"))
        elif kind == "exercise":
            gap, _, solution = split_gap(body)
            if web:
                next(outputs)
                text(f"```python\n{gap}\n```")
            else:
                out.append(new_code_cell(gap))
        else:
            cell = new_code_cell(body)
            if web:
                cell.outputs = clean(copy.deepcopy(next(outputs).outputs))
                names = {"setup": "Setup", "figure": "Code for this figure"}
                if kind in names:
                    options = {"code-fold": True, "code-summary": names[kind]}
                    if title:
                        options["fig-alt"] = title.replace("$", "").replace("\\", "")
                    cell.source = "".join(f"#| {k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in options.items()) + body
            out.append(cell)
            if kind == "figure" and title:
                figures += 1
                label = f"Figure {info['number']}.{figures}."
                text(f"::: {{.figure-caption}}\n**{label}** {title}\n:::" if web else f"*{label}* {title}")
    close()
    nb = new_notebook(cells=out, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i}"
    return nb


MISSING = ("this.parentElement.style.height='auto';this.insertAdjacentHTML('afterend',"
           "'<style>.plotly-graph-div{display:none}</style><p><em>The interactive figure needs a script from "
           "cdn.plot.ly, which could not be loaded. The next figure shows the same effect.</em></p>')")


def clean(outputs):
    """Plotly brings its own math library, which breaks the equations of the page. If Plotly cannot be loaded, say so."""
    for output in outputs:
        html = output.get("data", {}).get("text/html")
        if html:
            html = re.sub(r"<script[^>]*mathjax[^>]*></script>", "", html, flags=re.I)
            html = re.sub(r"<script[^>]*>\s*(?:if \(window\.MathJax|import \"https://cdn\.plot).*?</script>", "", html, flags=re.S)
            html = re.sub(r'(<script[^>]*src="https://cdn\.plot[^>]*)>', lambda m: f'{m[1]} onerror="{MISSING}">', html)
            output["data"]["text/html"] = html
    return outputs


def execute(cells):
    code = [split_gap(b)[1] if k == "exercise" else b for k, _, b in cells if k not in TEXT]
    nb = new_notebook(cells=[new_code_cell(c) for c in code])
    os.environ["PLOTLY_RENDERER"] = "notebook_connected"
    return NotebookClient(nb, timeout=600, kernel_name="python3").execute()


def make(chapter, cache):
    """Test and run one chapter, unless this very text has been run before."""
    info, cells = read(chapter)
    text = chapter.read_text() + (ROOT / "chapters/_setup.py").read_text() + "".join(map(inspect.getsource, (read, split_gap, test, execute)))
    done = cache / f"{chapter.stem}-{hashlib.sha1(text.encode()).hexdigest()[:12]}.ipynb"
    if not done.exists():
        subprocess.run([sys.executable, __file__, str(cache), "--test", chapter.name], check=True)
        run = execute(cells)
        for old in cache.glob(f"{chapter.stem}-*.ipynb"):
            old.unlink()
        nbformat.write(run, done)
    return info, cells, nbformat.read(done, 4)


def contents(chapters):
    """The chapter list of the front page."""
    out = ['```{=html}\n<div class="contents">']
    for k, part in enumerate(dict.fromkeys(i["part"] for _, i in chapters)):
        out.append(f"<h3>{'' if part == PARTS[-1] else f'Part {k + 1}: '}{part}</h3>\n<ol>")
        for name, i in chapters:
            if i["part"] == part:
                out.append(f'<li><span>{i["number"]}</span><a href="{Path(name).stem}.html">{i["title"]}</a>'
                           f'<span class="sum">{i["summary"]}</span><span class="time">{i["time"].replace("minutes", "min")}</span></li>')
        out.append("</ol>")
    return "\n".join(out + ["</div>\n```"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--quarto", default="quarto")
    parser.add_argument("--test", metavar="CHAPTER", help="only test this chapter")
    parser.add_argument("--jobs", type=int, default=2, help="chapters to run at the same time")
    args = parser.parse_args()
    if args.test:
        return test(ROOT / "chapters" / args.test)
    chapters = sorted((ROOT / "chapters").glob("[0-9]*.py"))
    settings = yaml.safe_load((ROOT / "site/_quarto.yml").read_text())
    repo = settings.pop("course-repo", None)
    source, cache, listed = args.out / "source", args.out / "cache", []
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        made = list(pool.map(lambda c: make(c, cache), chapters))
    shutil.rmtree(source, ignore_errors=True)
    shutil.copytree(ROOT / "site", source)
    (source / "notebooks").mkdir()
    for chapter, (info, cells, run) in zip(chapters, made):
        name = chapter.stem + ".ipynb"
        links = f"[Download the notebook](notebooks/{name}){{.btn .btn-primary download=\"{name}\"}}"
        if repo:
            links = (f"[Open in Colab](https://colab.research.google.com/github/{repo}/blob/notebooks/{name})"
                     "{.btn .btn-primary} " + links.replace("btn-primary", "btn-outline-primary"))
        info["site"] = settings["book"]["site-url"]
        info["links"] = links + " [Set up](setup.qmd){.btn .btn-link}"
        nbformat.write(notebook(info, cells, web=False), source / "notebooks" / name)
        nbformat.write(notebook(info, cells, web=True, run=run), source / name)
        listed.append((info["part"], name))
    index = source / "index.qmd"
    index.write_text(index.read_text().replace("{{chapters}}", contents([(c.name, i) for c, (i, _, _) in zip(chapters, made)])))
    (source / "notebook-requirements.txt").rename(source / "notebooks/requirements.txt")
    with zipfile.ZipFile(source / "notebooks/diffsim-course.zip", "w", zipfile.ZIP_DEFLATED) as pack:
        for file in sorted((source / "notebooks").iterdir()):
            if file.suffix == ".zip":
                continue
            pack.write(file, f"diffsim-course/{file.name}")
    book = settings["book"]["chapters"]
    for part in dict.fromkeys(p for p, _ in listed):
        pages = [n for p, n in listed if p == part]
        if part == PARTS[1]:
            pages.append("which_method.qmd")
        title = part if part == PARTS[-1] else f"Part {PARTS.index(part) + 1}: {part}"
        book.append({"part": title, "chapters": pages})
    (source / "_quarto.yml").write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))
    subprocess.run([args.quarto, "render", str(source)], check=True)
    shutil.rmtree(args.out / "site", ignore_errors=True)
    shutil.move(source / "_book", args.out / "site")


if __name__ == "__main__":
    main()
