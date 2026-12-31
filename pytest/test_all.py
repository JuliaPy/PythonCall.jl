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
            str(jl.jl_eval("first(Base.julia_cmd().exec)")),
            "--project=" + str(jl.jl_eval("dirname(Base.active_project())")),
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
    assert isinstance(m, juliacall.Jl)
    assert jl.isa(m, jl.Module)
    assert str(jl.nameof(m)) == "TestModule"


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
    assert jl.x.jl_to_py() is x
    jl.f = f
    assert jl.f.jl_to_py() is f
    jl.y = y
    assert jl.y.jl_to_py() is y
    assert jl.x.jl_to_py() is x
    assert jl.f.jl_to_py() is f
    assert jl.y.jl_to_py() is y
    assert jl.jl_eval("f(x)").jl_to_py() == 4


def test_issue_433():
    "https://github.com/JuliaPy/PythonCall.jl/issues/433"
    from juliacall import Main as jl

    # Smoke test
    jl.jl_eval("x=1\nx=1")
    assert jl.x == 1

    # Do multiple things
    out = jl.jl_eval(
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

    if jl.jl_eval('v"1.11.0-" <= VERSION < v"1.11.3"'):
        # Seems to be a Julia bug - hopefully fixed in 1.11.3
        pytest.skip("Test not yet supported on Julia 1.11+")

    # We make a bunch of python objects with no reference to them,
    # then call GC to try to finalize them.
    # We want to make sure we don't segfault.
    # We also programmatically check things are working by verifying the queue is empty.
    # Debugging note: if you get segfaults, then run the tests with
    # `PYTHON_JULIACALL_HANDLE_SIGNALS=yes python3 -X faulthandler -m pytest -p no:faulthandler -s --nbval --cov=pysrc ./pytest/`
    # in order to recover a bit more information from the segfault.
    jl.jl_eval(
        """
        using PythonCall, Test
        let
            pyobjs = map(pylist, 1:100)
            Threads.@threads for obj in pyobjs
                finalize(obj)
            end
        end
        GC.gc()
        @test !isempty(PythonCall.GC.QUEUE.items)
        PythonCall.GC.gc()
        @test isempty(PythonCall.GC.QUEUE.items)
        """
    )


@pytest.mark.parametrize("yld", [True, False])
def test_parallel_call(yld):
    """Tests that ordinary calls execute Julia code in parallel."""
    from concurrent.futures import ThreadPoolExecutor, wait
    from time import time
    from juliacall import Main as jl

    # Julia implementations of sleep which do and do not yield.
    if yld:
        # use sleep, which yields
        jsleep = jl.sleep
    else:
        # use Libc.systemsleep which does not yield
        jsleep = jl.Libc.systemsleep
    assert not hasattr(jsleep, "jl_call_nogil")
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


def test_concurrent_callback_roundtrips():
    """Python threads can yield in Julia and repeatedly call back into Python."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, get_ident
    from juliacall import Main as jl

    # Each worker crosses Python -> Julia -> Python -> Julia repeatedly. Checking
    # the OS thread in the Python callback catches restoring another worker's
    # borrowed thread state, while the start barrier makes state races likely on
    # both GIL and free-threaded builds without assuming how Julia schedules them.
    jl.jl_eval(
        """
        function _callback_roundtrip(callback, python_tid, start)
            total = 0
            for value in start:(start + 19)
                yield()
                @assert !PythonCall.C.has_tstate()
                total += pyconvert(Int, callback(python_tid, value))
            end
            return total
        end
        """
    )

    def callback(expected_tid, value):
        assert get_ident() == expected_tid
        return 2 * int(jl.identity(value))

    # Compile every Julia/Python/Julia path before entering Julia concurrently from
    # foreign Python threads. This keeps the test focused on runtime state handoff.
    warmup_start = 100
    assert jl._callback_roundtrip(callback, get_ident(), warmup_start) == 2 * sum(
        range(warmup_start, warmup_start + 20)
    )

    participants = 2
    start_barrier = Barrier(participants)

    def worker(start):
        python_tid = get_ident()
        start_barrier.wait()
        return jl._callback_roundtrip(callback, python_tid, start)

    with ThreadPoolExecutor(participants) as pool:
        results = list(pool.map(worker, range(participants)))

    for start, total in enumerate(results):
        assert total == 2 * sum(range(start, start + 20))


def test_ipython_output():
    """Check that the IPython extension forwards Julia output."""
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
    jl.jl_eval('() -> (println("hello"); sleep(0.1))')()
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


def test_parallel_jl_eval():
    """Check concurrent evaluation and recovery after a Julia error."""
    from concurrent.futures import ThreadPoolExecutor
    from time import time
    from juliacall import Main as jl, JuliaError

    assert jl.jl_eval("1 + 1").jl_to_py() == 2
    # precompile
    jl.jl_eval("Libc.systemsleep(0.01)")
    # the two sleeps only overlap if the GIL is released while they run
    pool = ThreadPoolExecutor(2)
    t0 = time()
    fs = [pool.submit(jl.jl_eval, "Libc.systemsleep(1)") for _ in range(2)]
    for f in fs:
        f.result()
    t1 = time() - t0
    assert 0.9 < t1 < 1.5
    # errors propagate and the GIL is locked again afterwards
    with pytest.raises(JuliaError):
        jl.jl_eval('error("boom")')
    assert jl.jl_eval("2 + 2").jl_to_py() == 4


@pytest.mark.parametrize("mode,value", [("existing", 2), ("strict", 3)])
def test_compiled_modules_option(mode, value):
    import os
    import subprocess
    import sys

    from juliacall import Main as jl

    if jl.jl_eval("VERSION < v\"1.11\"").jl_to_py():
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
            " print(jl.jl_eval('Base.JLOptions().use_compiled_modules'), end='')",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(value)
