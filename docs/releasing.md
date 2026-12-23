# Packaging and release

The distribution, Python package and console command are all `howhard`. The version's
single source is `src/howhard/__init__.py`. `flit_core` reads it dynamically, `--version`
prints it, and Sphinx uses the same value. Use stable `MAJOR.MINOR.PATCH` versions.
Increment the patch for compatible fixes, the minor for compatible additions, and the
major for incompatible public interfaces. While below 1.0, document any incompatible
change explicitly. Receipt and request format versions are separate compatibility contracts.
Keep the version fields in the portable, Claude Code and Antigravity plugin manifests
in sync with that Python version; distribution validation checks them in the source archive.
The [model and storage contracts](reference.md) define current protocol and selection
compatibility. The [changelog](changelog.md) retains release history and links to
upgrade guides archived in the corresponding release tags.

`flit_core` includes the Python package and its data in both distributions.
The `[tool.flit.sdist]` table in `pyproject.toml` selects additional source archive
files and excludes generated documentation. Both archives normalize permission bits
to `0644`, or `0755` if the owner can execute the file, regardless of build umask,
but `flit_core` preserves setuid, setgid and sticky bits (for example, a `02600` file
is stored as `02644`). `scripts/verify-wheel.py` refuses those special bits; if it
does, clear them in the checkout (for example, `chmod u-s,g-s,o-t <path>`) or rebuild
from a clean checkout without them, then rerun the build and verifier.
Build from a clean Git checkout with the executable bits preserved. Run
`scripts/verify-wheel.py` from that checkout. It requires normalized relative POSIX
member names and compares packaged files with the Git index, including executable bits
and symlink targets. Directories and symlinks must have stored mode `0755`. Untracked
source archive members and untracked wheel members under the Python package are refused.
Generated distribution metadata is allowed. The verifier also requires the `LICENSE` text
in both archives and an MIT declaration in the wheel metadata and the three plugin
manifests. Pass `--archives-only` to check the archives without installing the wheel.

Before release:

1. Set the intended stable package version and add a dated matching changelog section.
   A source version is a release candidate until published; a changelog entry alone
   does not assert that a release exists on PyPI.
2. Land the exact release commit through `agc land`, with `scripts/check` as its gate.
   The gate builds the wheel and source distribution, checks the version and packaged
   defaults, runs the complete behavioral suite and builds the canonical docs.
3. Build a wheel from the source distribution and install that exact wheel into a clean
   environment outside the checkout. Check `howhard --version`, package data through
   `importlib.resources`, the cold-start `context --candidates FILE` /
   `decide --seed 42` protocol using explicitly labeled synthetic forecasts, and the
   subsequent warm prototype `context --auto-decide` and provider-free warm `pick`
   checks. Cold-start `pick` still needs a configured inference provider.
4. Tag the verified commit `vX.Y.Z` and create a GitHub release only when requested.
   Attach the verified distributions and their SHA-256 checksums.
5. Upload to PyPI only if the user explicitly authorizes that upload. Implementation,
   tests, commits, pushes, merges, tags and GitHub releases do not authorize PyPI.

The workflows contain no upload credentials and do not publish packages. The connected
[Read the Docs site](https://howhard.readthedocs.io/en/latest/) builds Sphinx from this
repository with strict warnings and the same canonical index.
