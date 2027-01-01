# Repository Instructions

## Running tests
- **Julia tests**: Run from the project root with `julia --project -e 'using Pkg; Pkg.test()'`. Expect a warning about the General registry being unreachable in locked-down environments; PyCall tests are marked broken/skipped. With the currently installed Julia 1.13.1, the functional tests pass but Aqua's persistent-task subprocess check may fail because its `done.log` is not created.
- **Python tests**:
  - Copy `pysrc/juliacall/juliapkg-dev.json` to `pysrc/juliacall/juliapkg.json` before running (do **not** commit this copy).
  - Execute with `uv run pytest -s --nbval ./pytest` (add `--cov=pysrc` when coverage is needed).
- Sometimes `juliapkg` requires Julia 1.10–1.11. Juliaup provides Julia 1.11.9
  through the `1.11` channel. JuliaPkg selecting Julia 1.13.1 under
  uv's downloaded Python 3.10 fails to load `libjulia-codegen` because the Python
  process has loaded a `libstdc++.so.6` that lacks `GLIBCXX_3.4.30`. Set
  `PYTHON_JULIAPKG_EXE` to the absolute path of the Julia 1.11 executable when
  running this combination; `JULIAUP_CHANNEL=1.11` does not affect JuliaPkg's
  executable discovery here. To test Julia 1.12 or 1.13 instead, also prepend the
  repository's `.CondaPkg/.pixi/envs/default/lib` directory to `LD_LIBRARY_PATH` so
  the process uses its newer `libstdc++`.
- `julia --project=docs docs/make.jl` requires a valid Git `origin` so Documenter can infer
  source links; it fails during `makedocs` in checkouts without one.
- `Documenter.HTML` discovers its default edit-link branch with `git remote show
  origin`, which contacts the remote. Set `edit_link` explicitly for a local build
  without that network lookup; v1's docs use `edit_link="v1"`. Disabling source
  remotes alone does not prevent the HTML constructor's branch lookup.

The majority of tests live in the Julia package; Python tests cover functionality that cannot be exercised from Julia (e.g., JuliaCall-specific behavior). Run both suites—typically Julia first—in whichever order makes sense.

## Branch and CI compatibility
- On `v1`, JuliaCall uses `jl_eval` (returning a Julia wrapper), whereas `main` uses `seval`. Adapt tests brought over from `main` accordingly.
- The `v1` Python wrapper hierarchy uses `JlBase`, `Jl`, and `JlCollection`, unlike
  `main`'s `ValueBase`/`AnyValue` hierarchy. Keep the collection wrapper when porting
  `_jlwrap` changes. Wrapper modules load before `juliacall.Base` is assigned, so
  constructors must look it up through `juliacall` when called.
- For numeric Python fixtures, use `pycomplex(real, imag)` when a Python complex
  value is needed. Passing a Julia `Complex` directly to a Python constructor can
  produce a Julia wrapper, which NumPy may treat as a sequence rather than a scalar.
- External-interpreter Julia CI jobs do not install NumPy/pandas development
  dependencies. Keep synthetic conversion tests independent of them, and guard
  library-specific checks with module availability (without hiding import errors
  when a module is installed). Conda-backed jobs exercise those optional checks.
- The benchmark suite is shared across the compared revisions: `main` uses `pydel!`, while `v1` uses `unsafe_pydel`.
- `main` does not have `@pyregion`. Benchmark region wrappers must select a plain-body fallback before macro expansion; a runtime conditional around an unavailable macro still fails when loading the suite.
- Julia CI caches can preserve Conda's build metadata without its root environment. Rebuild `Conda` before building `PyCall` or running tests to recreate that directory.
- In restricted sandboxes, both suites need approval to write to the shared caches (`~/.julia` and `~/.cache/uv`).
- Julia also writes `~/.julia/logs/manifest_usage.toml` during dependency discovery,
  including PythonCall startup through CondaPkg. Cache permissions must include
  `~/.julia/logs`, in addition to compiled packages, artifacts and registries.
- Run the Julia and Python suites sequentially when sharing a Julia depot.
  Concurrent precompilation can remove a cache file while the `exe = @ENV`
  subprocess in `test/C.jl` is opening it, causing a spurious missing `.ji` error.
- Notebook tests start a Jupyter kernel using local sockets. A sandbox that blocks
  sockets can run the ordinary Python tests but cannot run `--nbval` successfully.
- Loopback TCP permission alone may be insufficient for notebook tests: ZeroMQ
  queries network interfaces via `getifaddrs`, which on Linux needs
  `AF_NETLINK`/`NETLINK_ROUTE` sockets. In the tested sandbox, loopback binding
  succeeded but creating a route Netlink socket failed with `EPERM`.
- Use the absolute installed Julia executable in a restricted sandbox to avoid
  Juliaup's configuration lock. Installed channels may differ from those listed above.
- On Julia 1.13.5, a generated function can fail with `UndefVarError` if its generator
  calls a helper defined later in the file. Define the helper first, as for
  `_unwrap_unionall` and `_type_lb` in `src/Utils/Utils.jl`.
- `JULIA_PKG_OFFLINE=true` lets JuliaPkg resolve the development Python test
  environment using installed packages without refreshing registries or cloning
  uncached package versions.
- `JULIA_CONDAPKG_ENV` must not point at an existing `.CondaPkg` directory.
  To run Aqua against an installed interpreter without creating a fresh Conda
  environment, use `JULIA_CONDAPKG_BACKEND=Null` and set `JULIA_PYTHONCALL_EXE`
  to that interpreter's absolute path.
- `test/runtests.jl` infers optional development dependencies from the CondaPkg
  backend. With the Null backend and an explicit Conda interpreter, PySide6 may
  be installed even though `Setup.devdeps` is false, causing the GUI test to
  incorrectly expect an import failure. Focused conversion tests are unaffected.
- Interrupted sandbox runs can leave a CondaPkg lock containing a PID from a
  different PID namespace. A reused small PID can make later runs wait for that
  lock indefinitely. Prefer an explicit installed Python/Null backend for
  focused conversion tests; do not remove a lock without checking its owner.
- To run focused tests with the root CondaPkg environment when `test/.CondaPkg`
  is locked, use `--project` from the root with `JULIA_LOAD_PATH=@:$PWD/test:@stdlib`
  and `JULIA_CONDAPKG_OFFLINE=true`. This makes TestItemRunner available while
  keeping the root project active. For example, run
  `using TestItemRunner; TestItemRunner.run_tests(pwd(); filter=i->i.name=="gui")`.
- `pysrc/juliacall/juliapkg.json` is tracked; restore its original contents after using the development copy for Python tests.

## Meta instructions
- A stale local manifest can report that PythonCall lacks `NetworkOptions` even when it is listed in `Project.toml`. Resolve the environment before retrying tests rather than treating this as a source dependency omission.
- When testing an older Julia version, a local manifest generated by newer Julia can fail on stdlib dependencies. Use a temporary environment with `Pkg.develop(path=pwd()); Pkg.test("PythonCall")` to resolve dependencies for that Julia version.
- CI caches Conda.jl build configuration without its root environment. Rebuild Conda after cache restore before PyCall is built; otherwise Julia 1.10 can fail before tests with "Path to conda environment is not valid".
- When you discover environment quirks, false assumptions, process fixes, or any other generally useful info, update this AGENTS.md so future coding agents have the information.
