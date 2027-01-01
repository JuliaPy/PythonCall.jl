# v1 Migration Guide

Use this guide to help with migrating code from v0.9 to v1.

## Conversion rules

`pyconvert(Any, x)` now prefers native vectors for general sequences, dictionaries
for mappings, sets for sets and arrays for supported array and buffer layouts.
Tuples prefer `Tuple`. Generic iterators remain lazy `PyIterable`
wrappers. Request `PyList`, `PyDict` or `PyArray` explicitly, or use source-specific
preferences such as `prefer=("builtins:list" => PyList,)` to select wrappers.

This also affects calls from JuliaCall. When a Python list, dict, set or supported
NumPy array becomes a native Julia container, changing its entries in Julia
leaves the original Python container unchanged. To share mutations, request
`PyList`, `PyDict`, `PySet` or `PyArray` in the Julia function signature.

The built-in rules no longer collect arbitrary iterables into vectors, tuples,
sets or pairs. For example, `pyconvert(Vector, d)` now fails for a Python dictionary
`d`. Use `collect(pyconvert(PyIterable, d))` to collect keys, or
`collect(pyconvert(PyIterable{Int}, it))` to consume an iterator of integers.
For sequences, both `pyconvert(Vector, x)` and `pyconvert(Tuple, x)` remain available.

Generic `numbers.Real` and `numbers.Complex` conversions through `__float__` and
`__complex__` have been removed: those methods can lose information before the
requested Julia conversion is attempted. Integral and rational sources keep
their exact representation rules; Python `float`, `complex` and supported NumPy
scalars keep dedicated rules. Other numeric types must register their own rules.

An exact `Py` target always returns the original Python object. Rules cannot
advertise `Py` or a union containing `Py` as their output. Use a Julia
representation or an explicit Python function for Python-to-Python transforms.

Rule priorities have been removed. Register rules with
`pyconvert_add_rule(source, T, f; scope=T)`. Use `scope=Any` for canonical rules
only when you own the Python source type. Otherwise scope the rule to a Julia
destination type you own. The output type must be a subtype of its scope.
With the default scope, a rule for `MyType` no longer participates in
`pyconvert(Any, x)`. Each registration returns a unique ID; use
`pyconvert_remove_rule(id)` or `pyconvert_replace_rule(id, source, T, f; scope=T)`
to remove or update it.

For a source such as `"mypackage:Outer.Item"`, make sure the class is reachable
as `sys.modules["mypackage"].Outer.Item`. If you define a class with `pyexec`
in a private namespace, expose it through a loaded module before using it
as a rule source.

Rules now return `nothing` to decline, a value to succeed, or `Some(value)` for
explicit success. Replace `pyconvert_unconverted()` with `nothing` and
`pyconvert_return(x)` with `Some(x)` (or simply `x` when it is neither `nothing`
nor a `Some`). `pytryconvert(T,x)` uses the same normalized convention: failure is
`nothing`, ordinary successes are raw values, and successful `nothing`/`Some`
values are wrapped once. Test `r === nothing` for failure and use `something(r)`
to recover a success, or `something(r, default)` for a default on failure.
Rule functions may accept `(ctx,T,x)` to propagate preferences explicitly with
`pyconvert(ctx,T,child)`. See [conversion to Julia](@ref py2jl) for scope, ordering
and context details.

Conversion defaults handle declined conversions. Errors in user conversion
code and Python array protocols propagate, including when a default is given.
Eager conversion raises an error on a cycle. Use a Python-backed wrapper
when shared identity or cyclic references are important.

## Core functionality

Comparisons (`==`, `<`, etc.) between Python objects `Py`,
used to return `Py` but now return `Bool`. The old behaviour was a pun but broke the
Base API behaviour of these functions. These comparisons will now raise an error if the
underlying Python operation does not return `bool`.

* Instead of `pytruth(Py(3) < Py(5))` use `Py(3) < Py(5)`.
* Instead of `Py(3) < Py(5)` use `Py(Py(3) < Py(5))`.
* Instead of `np.array([1,2,3]) < Py(3)` use `pylt(np.array([1,2,3]), 3)`. This is
  because comparisons on numpy arrays return arrays of `bool` rather than a single
  `bool`.
* Instead of `pylt(Bool, Py(3), Py(5))` you can use `Py(3) < Py(5)`.

Comparisons and arithmetic (`==`, `<`, `+`, `*`, etc.) between `Py` and `Number` have
been removed. The old behaviour broke the PythonCall convention that the boundary
between Python and Julia is explicit.

* Instead of `Py(3) < 10` use `Py(3) < Py(10)` or `pylt(Py(3), 10)`.
* Instead of `Py(5) * 6` use `Py(5) * Py(6)` or `pymul(Py(5), 6)`.
* Instead of `np.array([1,2,3]) < 3` use `pylt(np.array([1,2,3]), 3)`.

Most of the unsafe API has been removed: `getptr`, `pycopy!`, `pyisnull`, `pynew`, `PyNULL`,
`unsafe_pynext`. This means that a `Py` is immutable and non-NULL in the documented API
for PythonCall (mutability and NULLs are internal implementation details). These functions
were primarily used in packages to have global `Py` objects with this pattern:

```
module Foo
    using PythonCall

    const np = PythonCall.pynew()

    function __init__()
        PythonCall.pycopy!(np, pyimport("numpy"))
    end
end
```

We have recommended this alternate, safe pattern for a while now:

```
module Foo
    using PythonCall

    const np = Ref{Py}()

    function __init__()
        np[] = pyimport("numpy")
    end
end
```

* Instead of `PythonCall.pynew()` use `Ref{Py}()`.
* Instead of `PythonCall.pycopy!(x, y)` use `x[] = y`.
* Instead of `PythonCall.unsafe_pynext(x)` (and check for `pyisnull`) use `pynext(x, nothing)` (and check for `nothing`).

`pydel!` has been renamed to `unsafe_pydel` to highlight that it is an unsafe function.
It is now exported.

* Instead of `PythonCall.pydel!(x)` use `unsafe_pydel(x)`.

When a Python error is displayed in Julia, PythonCall no longer sets `sys.last_traceback`
and friends. This means that the Python post-mortem debugger `pdb.pm()` will no longer
work.

* Instead of `pdb.pm()` use `pdb.post_mortem(err[1].exception)`.

The `PythonCall.CONFIG.auto_fix_qt_plugin_path` config has been replaced with the
[`fix_qt_plugin_path` preference](@ref pythoncall-config).

* Instead of `PythonCall.CONFIG.auto_fix_qt_plugin_path = false`, set preference
  `pkg> preference add PythonCall fix_qt_plugin_path=false` or the env var
  `JULIA_PYTHONCALL_FIX_QT_PLUGIN_PATH=0`.

## Multi-threading

PythonCall now manages CPython thread states automatically. PythonCall operations can be
used from any Julia task or thread, including Julia code entered through JuliaCall, without
manually locking or unlocking the GIL.

The `PythonCall.GIL` module has been removed:

* Remove `PythonCall.GIL.lock` and `PythonCall.GIL.@lock` around individual PythonCall
  operations; each operation establishes the Python state it needs automatically.
* For a sequence of straight-line, Python-heavy operations, `@pyregion` is an optional
  optimization which amortizes thread-state transitions.
* Instead of `PythonCall.GIL.unlock(f)` or `PythonCall.GIL.@unlock expr` inside such a
  region, use `@pyregionbreak f()` or `@pyregionbreak expr`. A region break is useful
  around Julia code which may yield, wait, or block cooperatively.

For example, code which previously managed the GIL explicitly:

```julia
PythonCall.GIL.@lock begin
    x = pyimport("example").make_value()
    PythonCall.GIL.@unlock wait(event)
    x.finish()
end
```

can be written as:

```julia
@pyregion begin
    x = pyimport("example").make_value()
    @pyregionbreak wait(event)
    x.finish()
end
```

The outer `@pyregion` can also be omitted; the PythonCall operations remain correct, and
`wait(event)` then needs no annotation. Both macros nest safely.

JuliaCall similarly relinquishes Python resources automatically while arbitrary Julia code
runs. The `_jl_call_nogil` and `jl_call_nogil` methods have been removed; use an ordinary
call instead.

Finalizers no longer attach a Python thread state and block waiting for Python. If prompt
cleanup matters, call `PythonCall.GC.gc()` at a suitable point to drain queued decrefs.

## `PythonCall.GC`

This submodule has been changed to closer mimic the `Base.GC` API.

* Instead of `PythonCall.GC.enable()` use `PythonCall.GC.enable(true)`.
* Instead of `PythonCall.GC.disable()` use `PythonCall.GC.enable(false)`.

## Python wrappers (`PyArray`, etc.)

`PyArray` has been reparametrised from `PyArray{T,N,L,M,R}` to `PyArray{T,N,F}` where
`F` is a `Tuple` of `Symbol` flags replacing `L` (now `:linear`) and `M`
(now `:mutable`). The `R` parameter (the underlying raw type) is removed and now implied
by `T`.

* Instead of `PyArray{Int,2,true,true,Int}` use `PyArray{Int,2,(:mutable,:linear)}`.
* Instead of `PyArray{Bool,1,false,false,Bool}` use `PyArray{Bool,1,()}`.
* Instead of `PyArray{Py,2,false,false,PythonCall.Wrap.UnsafePyObject}` use `PyArray{Py,2,()}`.

Because the `R` parameter is removed, if the underlying array is of Python objects, the
`PyArray` must have eltype `Py`. Previously you could construct a `PyArray{String}` from
such a thing and the elements would be automatically `pyconvert(String, element)`-ed for
you.

* Instead of `PyArray{String}(x)` use `pyconvert.(String, PyArray{Py}(x))` if you are
  OK with taking a copy. Or use `mappedarray(x->pyconvert(String, x), PyArray{Py}(x))`
  from [MappedArrays.jl](https://github.com/JuliaArrays/MappedArrays.jl) to emulate the
  old behaviour.
* Same comments for `pyconvert(PyArray{String}, x)`.

## Julia wrappers (`JlDict`, etc.)

The wrapper types have been renamed.

* Instead of `juliacall.AnyValue` use `juliacall.Jl` (but see below).
* Instead of `juliacall.ArrayValue` use `juliacall.JlArray`.
* Instead of `juliacall.DictValue` use `juliacall.JlDict`.

Most methods on the `Jl` class return a `Jl` now instead of an arbitrary Python object
converted from the Julia return value. This makes generic programming easier and
more closely reflects the behaviour of `Py`.

* Instead of `jl.seval("1+2")` use `jl.jl_eval("1+2").jl_to_py()`.
* Instead of `jl.rand(5)[0]` use `jl.rand(5)[1].jl_to_py()`. Note the shift from 0-based
  to 1-based indexing - previously `jl.rand(5)` was a `juliacall.VectorValue` which
  supported Python 0-based indexing, but now `jl.rand(5)` is a `juliacall.Jl` which
  supports indexing by passing the arguments directly to Julia, which is 1-based.

Some wrapper types have been removed and can mostly be replaced with `Jl`.

* Instead of `juliacall.RawValue` use `juliacall.Jl`, since this behaves much the same
  now.
* Instead of `juliacall.IntegerValue` (and other number types) use `int`, `float`,
  `complex` or other numeric types as appropriate. Alternatively use `juliacall.Jl`
  which supports the basic arithmetic and comparison operators, but is not strictly a
  number.
* Instead of `juliacall.ModuleValue` use `juliacall.Jl`. The only benefit of
  `ModuleValue` was its `seval` method, which is now `Jl.jl_eval`.
* Instead of `juliacall.TypeValue` use `juliacall.Jl`. The only benefit of `TypeValue`
  was that indexing syntax (`jl.Vector[jl.Type]`) was converted to Julia's curly syntax
  (`Vector{Type}`) but `Jl` does this now (for types).

Methods with the `_jl_` prefix are renamed with the `jl_` prefix:
* Instead of `x._jl_help()` use `x.jl_help()`.
* Instead of `x._jl_display()` use `x.jl_display()`.

The `seval` function is now called `jl_eval`:
* Instead of `juliacall.Main.seval("1+2")` use `juliacall.Main.jl_eval("1+2")`.

Other methods, functions and attributes removed:
* Instead of `x._jl_raw()` use `x` (if already a `Jl`) or `Jl(x)`. This is because the
  old `AnyValue` and `RawValue` are replaced by `Jl`.
* Instead of `juliacall.convert(type, value)` use `juliacall.Jl(value, type)`.
* Instead of `juliacall.Pkg` you must import import it yourself, such as
  `juliacall.Main.jl_eval("using Pkg; Pkg")`.

On the Julia side, the `pyjl` function now always returns a `Jl`, whereas before it
would return one of the more specific wrappers (now called `JlDict`, `JlArray`, etc.).

* Instead of `pyjl([1, 2, 3])` use `pyjlarray([1, 2, 3])` if you need a `JlArray`.
* Instead of `pyjl(Dict())` use `pyjldict(Dict())` if you need a `JlDict`.
* Instead of `pyjl(Set())` use `pyjlset(Set())` if you need a `JlSet`.
* Continue to use `pyjl` if you are OK with the result being a `Jl`.
* Note that `Py([1, 2, 3])` still returns a `JlArray`, etc., only `pyjl` itself changed.
