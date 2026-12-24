import pytest


def test_import():
    import juliacall


def test_pythoncall_executable_runs_python():
    import subprocess
    import sys

    from juliacall import Main as jl

    code = '''\
using PythonCall
sys = pyimport("sys")
@assert pyconvert(String, sys.executable) == only(ARGS)
subprocess = pyimport("subprocess")
output = subprocess.check_output([sys.executable, "-c", "print(6, end='')"])
print(pyconvert(String, output.decode()))
'''
    result = subprocess.run(
        [
            str(jl.seval("first(Base.julia_cmd().exec)")),
            "--project=" + str(jl.seval("dirname(Base.active_project())")),
            "--startup-file=no",
            "-e",
            code,
            sys.executable,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "6"


def test_newmodule():
    import juliacall

    jl = juliacall.Main
    m = juliacall.newmodule("TestModule")
    assert isinstance(m, juliacall.ModuleValue)
    assert jl.isa(m, jl.Module)
    assert str(jl.nameof(m)) == "TestModule"


def test_convert():
    import juliacall

    jl = juliacall.Main
    for x, t in [(None, jl.Nothing), (True, jl.Bool), ([1, 2, 3], jl.Vector)]:
        y = juliacall.convert(t, x)
        assert isinstance(y, juliacall.AnyValue)
        assert jl.isa(y, t)


def test_interactive():
    import juliacall

    juliacall.interactive(True)
    juliacall.interactive(False)


def test_JuliaError():
    import juliacall

    jl = juliacall.Main
    assert isinstance(juliacall.JuliaError, type)
    assert issubclass(juliacall.JuliaError, Exception)
    try:
        juliacall.Base.error("test error")
        err = None
    except juliacall.JuliaError as e:
        err = e
    assert err is not None
    assert isinstance(err, juliacall.JuliaError)
    exc = err.exception
    assert jl.isa(exc, jl.ErrorException)
    assert str(exc.msg) == "test error"
    bt = err.backtrace
    assert bt is not None


def test_issue_394():
    "https://github.com/JuliaPy/PythonCall.jl/issues/394"
    from juliacall import Main as jl

    x = 3
    f = lambda x: x + 1
    y = 5
    jl.x = x
    assert jl.x is x
    jl.f = f
    assert jl.f is f
    jl.y = y
    assert jl.y is y
    assert jl.x is x
    assert jl.f is f
    assert jl.y is y
    assert jl.seval("f(x)") == 4


def test_issue_433():
    "https://github.com/JuliaPy/PythonCall.jl/issues/433"
    from juliacall import Main as jl

    # Smoke test
    jl.seval("x=1\nx=1")
    assert jl.x == 1

    # Do multiple things
    out = jl.seval(
        """
        function _issue_433_g(x)
            return x^2
        end
        _issue_433_g(5)
        """
    )
    assert out == 25


def test_julia_gc():
    from juliacall import Main as jl

    if jl.seval('v"1.11.0-" <= VERSION < v"1.11.3"'):
        # Seems to be a Julia bug - hopefully fixed in 1.11.3
        pytest.skip("Test not yet supported on Julia 1.11+")

    # We make a bunch of python objects with no reference to them,
    # then call GC to try to finalize them.
    # We want to make sure we don't segfault.
    # We also programmatically check things are working by verifying the queue is empty.
    # Debugging note: if you get segfaults, then run the tests with
    # `PYTHON_JULIACALL_HANDLE_SIGNALS=yes python3 -X faulthandler -m pytest -p no:faulthandler -s --nbval --cov=pysrc ./pytest/`
    # in order to recover a bit more information from the segfault.
    jl.seval(
        """
        using PythonCall, Test
        let
            pyobjs = map(pylist, 1:100)
            Threads.@threads for obj in pyobjs
                finalize(obj)
            end
        end
        GC.gc()
        @test isempty(PythonCall.GC.QUEUE.items)
        """
    )


@pytest.mark.parametrize(
    ["yld", "raw"], [(yld, raw) for yld in [False, True] for raw in [False, True]]
)
def test_call_nogil(yld, raw):
    """Tests that we can execute Julia code in parallel by releasing the GIL."""
    from concurrent.futures import ThreadPoolExecutor, wait
    from time import time
    from juliacall import Main as jl

    # julia implementation of sleep which unlocks the GIL
    if yld:
        # use sleep, which yields
        jsleep = jl.sleep
    else:
        # use Libc.systemsleep which does not yield
        jsleep = jl.Libc.systemsleep
    if raw:
        # test RawValue instead of AnyValue
        jsleep = jsleep._jl_raw()
    jsleep = jsleep._jl_call_nogil
    jyield = getattr(jl, "yield")
    # precompile
    jsleep(0.01)
    jyield()
    # use two threads
    pool = ThreadPoolExecutor(2)
    # run jsleep(1) twice concurrently
    t0 = time()
    fs = [pool.submit(jsleep, 1) for _ in range(2)]
    # submitting tasks should be very fast
    t1 = time() - t0
    assert t1 < 0.1
    # wait for the tasks to finish
    if yld:
        # we need to explicitly yield back to give the Julia scheduler a chance to
        # finish the sleep calls, so we yield every 0.1 seconds
        status = wait(fs, timeout=0.1)
        t2 = time() - t0
        while status.not_done:
            jyield()
            status = wait(fs, timeout=0.1)
            t2 = time() - t0
            assert t2 < 2.0
    else:
        wait(fs)
        t2 = time() - t0
    # executing the tasks should take about 1 second because they happen in parallel
    assert 0.9 < t2 < 1.5


def test_ipython_output_nogil():
    """Tests that Julia output under the IPython extension is safe while the GIL is unlocked."""
    import subprocess
    import sys

    pytest.importorskip("IPython")
    code = """
import io, os, sys
from IPython.core.interactiveshell import InteractiveShell
from juliacall import Main as jl, PythonCall
import juliacall.ipython
# Julia redirects file descriptors 1 and 2, so keep copies to report through.
out = os.fdopen(os.dup(1), "w")
err = os.fdopen(os.dup(2), "w")
# Like ipykernel, sys.stdout and sys.stderr are not file descriptors 1 and 2.
sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
class KernelShell(InteractiveShell):
    pass
juliacall.ipython.load_ipython_extension(KernelShell.instance())
try:
    jl.seval('() -> (println("hello"); sleep(0.1))')._jl_call_nogil()
    PythonCall._ipython._flush_stdio()
finally:
    err.write(sys.stderr.getvalue())
out.write(sys.stdout.getvalue())
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "hello\n"


def test_seval_nogil():
    """Tests that seval(..., nogil=True) evaluates code with the GIL released."""
    from concurrent.futures import ThreadPoolExecutor
    from time import time
    from juliacall import Main as jl, JuliaError

    assert jl.seval("1 + 1", nogil=True) == 2
    # precompile
    jl.seval("Libc.systemsleep(0.01)", nogil=True)
    # the two sleeps only overlap if the GIL is released while they run
    pool = ThreadPoolExecutor(2)
    t0 = time()
    fs = [pool.submit(jl.seval, "Libc.systemsleep(1)", nogil=True) for _ in range(2)]
    for f in fs:
        f.result()
    t1 = time() - t0
    assert 0.9 < t1 < 1.5
    # errors propagate and the GIL is locked again afterwards
    with pytest.raises(JuliaError):
        jl.seval('error("boom")', nogil=True)
    assert jl.seval("2 + 2", nogil=True) == 4


@pytest.mark.parametrize("mode,value", [("existing", 2), ("strict", 3)])
def test_compiled_modules_option(mode, value):
    import os
    import subprocess
    import sys

    from juliacall import Main as jl

    if jl.seval("VERSION < v\"1.11\""):
        pytest.skip("--compiled-modules=existing/strict requires Julia 1.11")
    # the parent process has loaded PythonCall, so its cache files exist for the
    # same flags (the child inherits PYTHON_JULIACALL_*) and it can load them without compiling
    env = os.environ.copy()
    env["PYTHON_JULIACALL_COMPILED_MODULES"] = mode
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from juliacall import Main as jl;"
            " print(jl.seval('Base.JLOptions().use_compiled_modules'), end='')",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(value)
