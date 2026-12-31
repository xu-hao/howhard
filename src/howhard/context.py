"""Immutable snapshots of changing project state."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from stat import S_ISREG


from . import _os_compat
from .config import packaged
from .validation import HowHardError, keys, number

SETTINGS = tomllib.loads(packaged("context.toml").decode())
FORMAT = SETTINGS["format"]
PROJECT_FORMAT = "howhard-project-v1"
DECISION_FORMAT = "howhard-decision-v11"
LEGACY_DECISION_V10 = "howhard-decision-v10"
LEGACY_DECISION_V9 = "howhard-decision-v9"
LEGACY_DECISION_V8 = "howhard-decision-v8"
LEGACY_DECISION_V7 = "howhard-decision-v7"
COUNTS = ("files", "source_bytes", "languages", "test_files", "manifests", "changed_files")
FLAGS = ("has_ci", "has_lockfile", "has_typing")
PARAMETERS = (*COUNTS, *FLAGS, "coverage")
IGNORED = {".git", ".howhard", "venv", "env", ".env", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "dist", "build", "_build", "htmlcov", "vendor", "target"}
SOURCE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".java", ".kt", ".swift", ".rb", ".php", ".cs", ".sh", ".sql", ".ex", ".exs", ".scala", ".vue", ".svelte"}
MANIFESTS = {"pyproject.toml", "package.json", "Cargo.toml", "go.mod", "Gemfile", "pom.xml", "build.gradle", "composer.json"}
LOCKFILES = {"uv.lock", "poetry.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "Cargo.lock", "go.sum", "Gemfile.lock"}
TYPING = {"pyrightconfig.json", "mypy.ini", ".mypy.ini", "tsconfig.json"}
# A few sentences on what the project is, written into the repository and kept with it.
DESCRIPTION_FILE = ".howhard-description"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_text(value, where="task_text"):
    if not isinstance(value, str):
        raise HowHardError(f"{where}: expected string")
    return value


def validate_parameters(value, *, complete=False):
    keys(value, PARAMETERS if complete else [], [] if complete else PARAMETERS, "project_context.parameters")
    for key, item in value.items():
        where = f"project_context.parameters.{key}"
        if key in FLAGS:
            if type(item) is not bool:
                raise HowHardError(f"{where}: expected boolean")
        elif key == "coverage":
            if item is not None and not 0 <= number(item, where) <= 1:
                raise HowHardError(f"{where}: expected fraction in [0, 1] or null")
        elif type(item) is not int or item < 0:
            raise HowHardError(f"{where}: expected non-negative integer")


def validate_description(value, where="project_context.description"):
    """A project description as written: nonempty, without surrounding space, and short."""
    validate_text(value, where)
    if not value or value != value.strip():
        raise HowHardError(f"{where}: expected nonempty text without surrounding whitespace")
    if len(value) > SETTINGS["description_limit"]:
        raise HowHardError(f"{where}: {len(value):,} characters; shorten it to at most "
                           f"{SETTINGS['description_limit']:,}")
    return value


def validate_project(value):
    # A snapshot carries ``description`` only when the project had a description file.
    keys(value, ["format", "parameters", "text", "revision", "fingerprint", "truncated"], ["description"],
         where="project_context")
    if value["format"] != PROJECT_FORMAT:
        raise HowHardError("project_context.format: unsupported version")
    validate_parameters(value["parameters"], complete=True)
    validate_text(value["text"], "project_context.text")
    if len(value["text"]) > SETTINGS["text_limit"]:
        raise HowHardError("project_context.text: exceeds snapshot text limit")
    if "description" in value:
        validate_description(value["description"])
    revision = value["revision"]
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision)):
        raise HowHardError("project_context.revision: expected Git object id or null")
    if not isinstance(value["fingerprint"], str) or not re.fullmatch(r"[0-9a-f]{64}", value["fingerprint"]):
        raise HowHardError("project_context.fingerprint: expected SHA-256")
    if type(value["truncated"]) is not bool:
        raise HowHardError("project_context.truncated: expected boolean")
    return value


def git(directory, *args):
    target = _os_compat.strip_win32_extended_prefix(os.fspath(directory))
    try:
        result = subprocess.run(["git", "--no-optional-locks", "-C", target, *args], capture_output=True, timeout=5)
        return result.stdout if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _safe_resolve(path, *, is_win32=False):
    try:
        return _os_compat.resolve_path(path, is_win32=is_win32)
    except OSError:
        return None


def capture_project(config, overrides=None, *, required_path=None):
    """Read the current working tree; never revisit it when reading historical rows."""
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise HowHardError("project_context: expected snapshot or parameter object")
        if "format" in overrides:
            return json.loads(canonical(validate_project(overrides)))
        validate_parameters(overrides)
    win32 = _os_compat.is_win32_platform()
    root = _os_compat.resolve_path(config.project_root, is_win32=win32)
    state_root = _os_compat.resolve_path(config.state_root, is_win32=win32)
    excluded = {_os_compat.resolve_path(config.path(s["path"]), is_win32=win32) for s in config.data["logs"]}
    excluded.add(_os_compat.resolve_path(config.journal_path, is_win32=win32))
    listing = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    included = {os.fsdecode(p) for p in listing.split(b"\0") if p} if listing is not None else None
    def candidates():
        if included is not None:
            for name in sorted(included):
                yield Path(name), root / name
        else:
            for current, dirs, files in os.walk(root, followlinks=False):
                kept = []
                for d in sorted(dirs):
                    if _os_compat.is_ignored_part(d, IGNORED, is_win32=win32):
                        continue
                    sub = Path(current) / d
                    if _os_compat.is_link_or_junction(sub):
                        continue
                    sub_resolved = _safe_resolve(sub, is_win32=win32)
                    if sub_resolved is None or _os_compat.is_same_or_subpath(sub_resolved, state_root, is_win32=win32):
                        continue
                    kept.append(d)
                dirs[:] = kept
                for name in sorted(files):
                    path = Path(current) / name
                    yield path.relative_to(root), path

    paths, resolved_paths, truncated = [], set(), False
    for relative, path in candidates():
        if any(_os_compat.is_ignored_part(part, IGNORED, is_win32=win32) for part in relative.parts):
            continue
        if _os_compat.is_link_or_junction(path):
            continue
        resolved = _safe_resolve(path, is_win32=win32)
        if (
            resolved is None
            or resolved in excluded
            or _os_compat.is_same_or_subpath(resolved, state_root, is_win32=win32)
            or not _os_compat.is_same_or_subpath(resolved, root, is_win32=win32)
        ):
            continue
        paths.append((relative, path))
        resolved_paths.add(resolved)
        if len(paths) >= SETTINGS["file_limit"]:
            truncated = True
            break
    if required_path is not None and _os_compat.resolve_path(required_path, is_win32=win32) not in resolved_paths:
        raise HowHardError("retrieval.path: file is outside the captured snapshot (ignored, excluded or beyond the scan limit)")
    params = {key: 0 for key in COUNTS}
    params.update({key: False for key in FLAGS}, coverage=None)
    languages, descriptors, stamps, sources = set(), [], [], []
    for relative, path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        if not S_ISREG(stat.st_mode):
            continue
        params["files"] += 1
        stamps.append([relative.as_posix(), stat.st_size, stat.st_mtime_ns])
        name, suffix = path.name, path.suffix.lower()
        if suffix in SOURCE_SUFFIXES:
            languages.add(suffix)
            params["source_bytes"] += stat.st_size
            sources.append((hashlib.sha256(os.fsencode(relative.as_posix())).digest(), path))
        if any(p.lower() in ("test", "tests", "__tests__", "spec") for p in relative.parts[:-1]) or name.startswith("test_") or ".test." in name or name.endswith("_test.go"):
            params["test_files"] += 1
        params["has_ci"] |= relative.parts[:2] == (".github", "workflows") or name in (".gitlab-ci.yml", "Jenkinsfile", ".travis.yml")
        params["has_lockfile"] |= name in LOCKFILES
        params["has_typing"] |= name in TYPING or suffix in (".ts", ".tsx")
        params["manifests"] += name in MANIFESTS
        if name.lower().startswith("readme") or name in MANIFESTS:
            try:
                content = path.open("rb")
                with content:
                    descriptor = content.read(SETTINGS["text_limit"]).decode("utf-8", errors="replace")
                if win32:
                    descriptor = descriptor.replace("\r\n", "\n")
                descriptors.append((relative.as_posix(), descriptor))
                if name == "pyproject.toml":
                    params["has_typing"] |= "[tool.mypy" in descriptor or "[tool.pyright" in descriptor
            except OSError:
                continue
    params["languages"] = len(languages)
    # Use a stable path set, not status text: filenames with spaces/newlines remain intact.
    changed_paths = set()
    changed = git(root, "ls-files", "-z", "--modified", "--deleted", "--others", "--exclude-standard")
    if changed is not None:
        changed_paths = {os.fsdecode(p) for p in changed.split(b"\0") if p}
        staged = git(root, "diff", "--cached", "--name-only", "-z", "--no-renames")
        if staged is not None:
            changed_paths.update(os.fsdecode(p) for p in staged.split(b"\0") if p)
        kept_changed = set()
        for p in changed_paths:
            if any(_os_compat.is_ignored_part(part, IGNORED, is_win32=win32) for part in Path(p).parts):
                continue
            resolved_p = _safe_resolve(root / p, is_win32=win32)
            if resolved_p is None or resolved_p in excluded or _os_compat.is_same_or_subpath(resolved_p, state_root, is_win32=win32):
                continue
            kept_changed.add(p)
        changed_paths = kept_changed
        params["changed_files"] = len(changed_paths)
    revision = git(root, "rev-parse", "--verify", "HEAD")
    revision = revision.decode().strip() if revision else None
    snippets = []
    for _, path in sorted(sources)[:SETTINGS["source_files"]]:
        try:
            with path.open("rb") as handle:
                snippet = handle.read(SETTINGS["source_chars"]).decode("utf-8", errors="replace")
                snippets.append(snippet.replace("\r\n", "\n") if win32 else snippet)
        except OSError:
            continue
    budget = SETTINGS["text_limit"] // 2
    # Each README and manifest starts with a file mark, the top-level README first; an end mark
    # says whether the last of them was cut. The project description is read from these marks.
    descriptors.sort(key=lambda item: _document_rank(item[0]))
    documentation = "\n".join(f"{FILE_MARK}{path}\n{content.replace(FILE_MARK, '')}" for path, content in descriptors)
    if documentation:
        end = "\n" + FILE_MARK
        if len(documentation) + len(end) > budget:
            documentation, end = documentation[:budget - len(end) - 1], end + "…"
        documentation += end
    source_text = "\n".join(snippets)[:budget - 1]
    text = "\n".join(part for part in (documentation, source_text) if part)
    params.update(overrides or {})
    value = {"format": PROJECT_FORMAT, "parameters": params, "text": text, "revision": revision,
             "fingerprint": digest([params, text, revision, stamps, sorted(changed_paths)]), "truncated": truncated}
    # The description file is one of the captured files, so its size and time are in the fingerprint.
    description = next((path for relative, path in paths if relative == Path(DESCRIPTION_FILE)), None)
    if description is not None:
        try:
            written = description.read_bytes()[:SETTINGS["text_limit"]].decode(
                "utf-8-sig" if win32 else "utf-8", errors="replace"
            ).strip()
            if win32:
                written = written.replace("\r\n", "\n")
        except OSError:
            written = ""
        if written:
            value["description"] = validate_description(written, DESCRIPTION_FILE)
    return validate_project(value)


def validate_row_context(row, where):
    fields = {"task_text", "project_context", "context_encoder"}
    present = fields & row.keys()
    if not present and row["amends"] is not None:
        return
    if present != fields:
        raise HowHardError(f"{where}: task_text, project_context and context_encoder must occur together")
    if row["context_encoder"] != FORMAT:
        raise HowHardError(f"{where}.context_encoder: unsupported version")
    validate_text(row["task_text"], f"{where}.task_text")
    if row["project_context"] is not None:
        try:
            validate_project(row["project_context"])
        except HowHardError as exc:
            raise HowHardError(f"{where}.{exc}") from exc


# A snapshot's text holds its README and manifest files, then the heads of its source files. Since
# 7.1.0 a line of a form feed and the file's path starts each README or manifest, and a form feed
# alone ends them (followed by "…" when the last was cut). Text stored before has no marks.
FILE_MARK = "\f"
# Top-level README names in the order a description is read from them; other READMEs follow.
README_NAMES = ("readme.md", "readme.rst", "readme.txt", "readme", "readme.markdown")


def _document_rank(path):
    """Sort key: top-level READMEs first, the usual names before translations, then the rest."""
    lower = path.lower()
    if "/" in path or not lower.startswith("readme"):
        return (2, 0, path)
    return (0, README_NAMES.index(lower), path) if lower in README_NAMES else (1, 0, path)


def _documents(text):
    """The marked files of ``text`` as ``(path, content, whole)``, or None for unmarked text."""
    if not text.startswith(FILE_MARK):
        return None
    documents, path, lines = [], None, []
    for line in text.split("\n"):
        if line.startswith(FILE_MARK):
            if path is not None:
                documents.append((path, "\n".join(lines), line != FILE_MARK + "…"))
            path, lines = line[1:], []
            if path in ("", "…"):
                return documents
        else:
            lines.append(line.removesuffix("\r") if _os_compat.is_win32_platform() else line)
    if path is not None:
        documents.append((path, "\n".join(lines), False))
    return documents


_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s*#")
# A Markdown setext or reStructuredText title underline: a run of one punctuation character.
_UNDERLINE = re.compile(r"^\s*([=\-~^*+#\"'`])\1{2,}\s*$")
# Sections whose prose says how to install, use or contribute, not what the project is.
# Whole words only, and never the document's own title, which names the project.
_ASIDE = re.compile(r"\b(install(ation|ing)?|licen[cs](e|es|ing)|contribut(e|ing|ors?|ions?)|usage|quick ?start|"
                    r"getting started|build(ing)?|testing|tests?|development|setup|set up|requirements|change ?log|"
                    r"releases?|release notes|(table of )?contents|support|faq|credits|acknowledge?ments|authors|"
                    r"citation|citing|security|roadmap|to ?do)\b", re.I)
# A reStructuredText directive or comment; its indented options and body follow it.
_DIRECTIVE = re.compile(r"^(\s*)\.\.(\s|$)")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_LIST = re.compile(r"^\s*([*+\-]|\d+[.)])\s+")
# Tables, quotes, shell prompts, JSON lines and comment openers. Wrapped prose can begin a line
# with almost anything else, such as a parenthesis.
_OTHER = re.compile(r"^\s*([|>${}\"/]|\*/)")
_CODE = re.compile(r"^([rRbBuUfF]{0,2}(\"\"\"|''')|#!|//|/\*|--\s|(CREATE|SELECT|INSERT|UPDATE|DELETE|ALTER|DROP)\s|#include\b|package\s+[\w.]+;?\s*$|import\s+[\w.{*]"
                   r"|from\s+[\w.]+\s+import\b|(pub\s+)?(fn|func|def|class|struct|enum|impl|interface)\s+\w"
                   r"|use\s+[\w:]+;|module\.exports|export\s+(default|const|function|class)\b|(const|let|var)\s+\w+\s*=)")
_ASSIGNMENT = re.compile(r"^\s*[\w.\-\"]+\s*=")
_TAG = re.compile(r"<[^<>\n]*>")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\](\([^)]*\)|\[[^\]]*\])")
_MANIFEST = re.compile(r"(?m)^\s*\"?description\"?\s*[:=]\s*\"((?:[^\"\\\n]|\\.){1,1000})\"")


def _words(line, continuing=False):
    """The line as plain words, or None when it is not prose (too short, code-like or not letters).

    A line that continues a paragraph may be short; one that starts a paragraph needs three words.
    """
    if _ASSIGNMENT.match(line) or any(c in line for c in "{}|") or re.search(r"\w\(", line):
        return None
    words = _LINK.sub(r"\1", _IMAGE.sub("", _TAG.sub("", line)))
    words = re.sub(r"`([^`]*)`", r"\1", words)
    words = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", words)
    words = re.sub(r"(?<!\w)_{1,2}([^_]+)_{1,2}(?!\w)", r"\1", words)
    words = re.sub(r"\s+", " ", words).strip()
    # Scripts written without spaces count about one word for every two characters.
    count = len(words.split()) + len(_CJK.findall(words)) // 2
    if count < (1 if continuing else 3) or sum(c.isalpha() for c in words) < 0.6 * len(words.replace(" ", "")):
        return None
    return words


def _decoration(line):
    """HTML blocks, images, badges and lines of only links: skipped wherever they occur."""
    rest = _LINK.sub("", _IMAGE.sub("", _TAG.sub("", line)))
    return line.lstrip().startswith("<") or not re.search(r"[A-Za-z]{2}", rest)


_END = r"[.!?。！？][\"')\]*_」』]*"


def _sentences(text, limit):
    """Whole sentences of ``text`` up to ``limit`` characters; a first sentence over it is cut at a word."""
    kept = ""
    for sentence in re.split(r"(?<=[.!?])\s+|(?<=[。！？])", text):
        if not sentence:
            continue
        joined = kept + ("" if not kept or kept.endswith(("。", "！", "？")) else " ") + sentence
        if len(joined) > limit:
            break
        kept = joined
    if not kept:
        kept = text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return kept


def _closed(paragraph):
    """A paragraph ending as a sentence: a closing colon becomes a full stop, a bare end gains one."""
    if re.search(_END + "$", paragraph):
        return paragraph
    return paragraph.rstrip(":;,") + "."


def derived_description(text):
    """The opening prose of the project's top-level README in ``text``, or else its manifest's description.

    Prose lines and list items from the first one on are kept until the next heading, code block,
    table, quote or other non-prose line, then cut on a sentence boundary at about 600 characters.
    Titles, images, badges, HTML, directives and lines of only links are skipped, and so are
    sections about installing, usage, building, contributing or the license.
    """
    limit = SETTINGS["description_chars"]
    documents = _documents(text)
    if documents is None:
        # Unmarked text, stored before 7.1.0: a README, if any, is at its start, and source heads
        # end it; the text may have been cut mid-sentence.
        prose, manifests = _opening_prose(text, limit, whole=False, code_ends=True), text
    else:
        readmes = sorted((d for d in documents if _document_rank(d[0])[0] < 2), key=lambda d: _document_rank(d[0]))
        prose = _opening_prose(readmes[0][1], limit, whole=readmes[0][2], code_ends=False) if readmes else ""
        manifests = "\n".join(content for path, content, _ in documents if _document_rank(path)[0] == 2)
    if prose:
        return prose
    found = _MANIFEST.search(manifests)
    if found:
        written = re.sub(r"\\(.)", r"\1", found.group(1))
        return _sentences(re.sub(r"\s+", " ", written).strip(), limit)
    return ""


def _opening_prose(text, limit, *, whole, code_ends):
    """The first prose paragraphs of README ``text``; ``whole`` says no capture limit cut it."""
    fenced, paragraphs, current = False, [], []

    def flush(interrupted=False):
        """End the paragraph; one cut off by a non-prose line keeps only its finished sentences."""
        if current:
            paragraph = " ".join(current)
            if interrupted and not re.search(f"({_END}|:)$", paragraph):
                ends = re.finditer(r"[.!?](?=\s)|[。！？]", paragraph)
                paragraph = paragraph[:max((m.end() for m in ends), default=0)].strip()
            if paragraph:
                paragraphs.append(_closed(paragraph))
            current.clear()

    lines = text.splitlines()
    commented = aside = titled = False
    directive = None  # The indentation of the directive whose body is being skipped.
    for index, raw in enumerate(lines):
        collecting = bool(paragraphs or current)
        if commented or raw.lstrip().startswith("<!--"):
            commented = "-->" not in raw[raw.find("<!--") + 4 if not commented else 0:]
            continue
        if _FENCE.match(raw):
            if collecting:
                flush(interrupted=True)
                break
            fenced = not fenced
            continue
        if fenced:
            continue
        if directive is not None:
            if not raw.strip() or len(raw) - len(raw.lstrip()) > directive:
                continue
            directive = None
        if not raw.strip():
            flush()
            continue
        opened = _DIRECTIVE.match(raw)
        if opened:
            directive = len(opened.group(1))
            continue
        if _UNDERLINE.match(raw):
            continue  # Its title was the line before.
        following = lines[index + 1] if index + 1 < len(lines) else ""
        title = _HEADING.match(raw) or (_UNDERLINE.match(following) and len(following.strip()) >= len(raw.strip()) / 2)
        if (code_ends and _CODE.match(raw)) or (collecting and (title or _OTHER.match(raw))):
            flush(interrupted=True)
            break
        if title:
            # The document's own title: a first heading of level one, or underlined.
            document_title = not titled and not re.match(r"^\s*##", raw)
            aside, titled = not document_title and bool(_ASIDE.search(raw)), True
            continue
        if aside or _OTHER.match(raw) or _decoration(raw):
            continue
        item = _LIST.match(raw)
        words = _words(raw[item.end():] if item else raw, continuing=bool(current) and not item)
        if words is None:
            if collecting:
                flush(interrupted=True)
                break
            continue
        if item:
            flush()  # Each item is a paragraph; its indented continuation lines join it.
        current.append(words)
    else:
        flush(interrupted=not whole)  # A capture limit may have cut the last sentence.
    return _sentences(" ".join(paragraphs), limit) if paragraphs else ""


def project_description(project):
    """What retrieval, the independent baseline reader and the memory reader are told the project is.

    The description file captured with the snapshot when there was one, else the description
    derived from the snapshot's text. Both baseline requests and memory-phase reader requests
    (including historical evidence rows, via ``visible_request`` and ``reader_context``) show
    this description in place of captured project files. A snapshot without a project gives
    the empty text.
    """
    if not project:
        return ""
    if "description" in project:
        return re.sub(r"\s+", " ", project["description"])
    return derived_description(project.get("text", ""))


def description_notice(config, project):
    """Where the request's project description came from, and a nudge when it may need writing again.

    ``stale`` names the commits when Git shows the top-level README changed after the description
    file last did. Many README edits do not change what a project is, so this only asks the
    calling agent to look; nothing is refused.
    """
    text = project_description(project)
    if project and "description" in project:
        source = "file"
    else:
        source = "derived" if text else "none"
    result = {"source": source, "text": text, "file": DESCRIPTION_FILE, "stale": None}
    if source == "file" and config.project_root is not None:
        root = config.project_root
        written = git(root, "log", "-1", "--format=%H", "--", DESCRIPTION_FILE)
        readme = git(root, "log", "-1", "--format=%H", "--", ":(icase)README*")
        written, readme = (v.decode().strip() if v else "" for v in (written, readme))
        revising = git(root, "status", "--porcelain", "--", DESCRIPTION_FILE)
        if (written and readme and written != readme and not revising
                and git(root, "merge-base", "--is-ancestor", written, readme) is not None):
            result["stale"] = {"description_commit": written, "readme_commit": readme,
                               "notice": f"The README changed in {readme[:12]} after {DESCRIPTION_FILE} last changed "
                                         f"in {written[:12]}. If the project's purpose, scope or main languages "
                                         f"changed, revise {DESCRIPTION_FILE}."}
    return result


def reader_context(context):
    """A task context or historical evidence row for a reader: the project's description, not its files.

    Used for independent baseline requests and, via ``visible_request``, for memory-phase reader
    requests and their historical evidence rows. The captured project text (READMEs, manifests,
    source heads) stays in the snapshot; the reader gets the observable parameters, the revision
    and the same description that retrieval uses.
    """
    result = deepcopy(context)
    project = result.get("project_context")
    if isinstance(project, dict):
        result["project_context"] = {"parameters": project.get("parameters", {}), "revision": project.get("revision"),
                                     "description": project_description(project)}
    return result
