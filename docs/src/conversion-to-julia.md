# [Conversion to Julia](@id py2jl)

## [Conversion rules](@id py2jl-conversion)

Use `pyconvert(T, x)` to convert a Python object to a Julia type. With
`pyconvert(T, x, default)`, a declined conversion returns `default`.
Exceptions raised during conversion propagate in either form.
JuliaCall uses `T=Any` when passing Python arguments into Julia.

An exact `Py` target returns `Py(x)` directly, including with a context,
preferences, a default or `pytryconvert`. A preference that selects `Py`
also returns the original Python object. For a union such as `Union{Int,Py}`,
ordinary rules try the other arms before falling back to `Py`.

Canonical conversions prefer native Julia values: integers become `Int` or
`BigInt` according to their value; floats, complex numbers, strings and
`None` become `Float64`, `ComplexF64`, `String` and `nothing`.
Numeric conversion uses each supported source's representation: integral and
rational sources convert through Julia integers and rationals, while Python
`float` and `complex` use their stored floating-point representations. Supported
NumPy scalars have dedicated rules. Other numeric types need explicit rules;
membership in `numbers.Real` or `numbers.Complex`, or implementing `__float__`
or `__complex__`, does not by itself enable conversion. An exact conversion
that declines cannot be retried through those potentially inexact methods.

Python sequences such as lists and deques default to `Vector` and also support
an explicit `Tuple` target. Python tuples prefer `Tuple` and named tuples retain
their names. A two-item tuple also supports an explicit `Pair` target.
More specific rules take precedence for strings, bytes and ranges.
Python mappings become dictionaries and Python sets, including frozensets,
become sets. For example,
`pytryconvert(Vector, d)` returns `nothing` for a Python dictionary `d`.
To collect its keys, use `collect(pyconvert(PyIterable, d))`.

Supported array and buffer layouts produce native Julia arrays. For example,
NumPy `complex128` arrays become arrays of `ComplexF64` and object arrays
become arrays of `Py`. Explicit `PyList`, `PyDict`, `PySet` and `PyArray`
targets select Python-backed wrappers.
Generic iterables and iterators remain lazy `PyIterable` wrappers.
To consume an iterator explicitly, use `collect(pyconvert(PyIterable{Int}, it))`.

The native array rule first constructs a `PyArray` and then copies its elements.
For NumPy fixed-width strings and byte-swapped numbers, the layout is unsupported.
An iterable array of these types falls back to `PyIterable{Any}` for an `Any` target.
Both `pytryconvert(Array, x)` and `pytryconvert(PyArray, x)` return `nothing`.
For one-dimensional arrays, you can collect strings or bytes explicitly.
For swapped numbers, ask NumPy for native byte order before converting.

```julia
np = pyimport("numpy")
u = np.array(["a", "bc"]; dtype="U3")
b = np.array(pylist([b"a", b"bc"]); dtype="S3")
x = np.array([1, 2]; dtype=np.dtype("int32").newbyteorder("S"))
collect(pyconvert(PyIterable{String}, u))          # ["a", "bc"]
collect(pyconvert(PyIterable{Vector{UInt8}}, b))   # two byte vectors
pyconvert(Array, x.astype("int32"))                 # Int32[1, 2]
```

Native vector and set element types are inferred using Julia's `Base.promote_typejoin`,
without converting the individual values to a promoted numeric type.
Dictionary keys and values are inferred independently. Keys and set elements
that compare equal under Julia's `isequal` can merge during conversion.
Empty unconstrained containers use `Any`. Explicit element types are honored.
Abstract bounds such as `Vector{<:Real}` constrain each recursive conversion
and the inferred element type.

Eager conversion raises an error if a rule encounters the same Python object
and target again on the active conversion path. This also applies to
`pytryconvert` and `pyconvert` with a default. Repeated references in different
branches convert independently, so native containers can lose shared identity.
Use a Python-backed wrapper such as `PyList` to retain the original object.

## Preferences and context

```julia
pyconvert(Any, x; prefer=(
    "list" => PyList,
    "dict" => PyDict,
    "numpy:ndarray" => PyArray,
))
ctx = PyConvertContext(; prefer=("list" => PyList,))
pyconvert(ctx, Vector, x)
```

Preferences are tried in supplied order. Each matching source attempts normal
conversion to the intersection of the preferred type and the requested type.
A decline continues to the next preference; an exception propagates.
Ordinary conversion follows all preferences and does not reapply them at
that level. Preferences do not alter the registry or source ordering.
They are most useful for representation families; a narrow scalar preference
such as `Int8` can override a more appropriate canonical conversion.

Context propagation is explicit: a rule calls `pyconvert(ctx, T, child)`
to propagate preferences, or `pyconvert(T, child)` for independent conversion.
Native vectors, sets, dictionaries, tuples, named tuples and pairs propagate
preferences to their elements. Lazy wrappers convert elements on access using
their declared element types and a fresh context.

## [Custom rules](@id py2jl-conversion-custom)

A rule advertises a Python source `t`, Julia output `T`, destination
`scope=S` (default `T`), and conversion function. Register rules in
`__init__`, rather than during precompilation.

```julia
function from_python(ctx, ::Type{MyArray}, x)
    child = pytryconvert(ctx, Vector, x)
    child === nothing && return nothing
    MyArray(something(child))
end
id = pyconvert_add_rule("builtins:list", MyArray, from_python; scope=MyArray)
pyconvert_replace_rule(id, "builtins:list", MyArray, from_python; scope=MyArray)
pyconvert_remove_rule(id)
```

Every add creates a unique, increasing ID, even for identical rules.
Replacement preserves the ID and creation position. Unknown IDs throw
`KeyError`. Additions, removals, replacements and resolution of pending
rules invalidate conversion caches.

A rule's output must satisfy `T <: S`. Registration and replacement reject
invalid scopes and explicit `Py` outputs, including unions containing `Py`.
Rules advertising `Any` are allowed.

For requested type `R`, keep only normalized request arms that are subtypes
of `S` and intersect those arms with `T`. For example, a rule scoped to
`Vector` can handle the `Vector{Int}` arm of
`Union{Vector{Int},AbstractVector{String}}` but cannot handle the other arm.
Julia's union normalization can erase an explicit
subtype opt-in: `Union{AbstractArray,MyArray}` is just `AbstractArray`.
Abstract and UnionAll output and scope types are supported.

Canonical rules use `scope=Any`. Only the owner of the Python source
should register them; PythonCall owns Python built-ins and standard-library
types for this purpose. Other packages must own their destination scope.
For example, a `list -> MyArray` rule scoped to `MyArray` cannot affect
`pyconvert(Any,x)` or `pyconvert(AbstractArray,x)`.

Rules return `nothing` to decline, an ordinary value to succeed, or
`Some(value)` for explicit success. Use `Some(nothing)` to successfully
return `nothing`, and `Some(Some(value))` to return an actual `Some`.
Prefer returning ordinary values directly. An unnecessary `Some` can allocate
when its concrete type crosses a dispatch boundary; built-in rules wrap only
successful `nothing` and `Some` values.
`pytryconvert([ctx,] T,x)` returns `nothing` on failure and normalizes successes
to the same convention: ordinary values directly, `Some(nothing)` for a
successful nothing, and `Some(Some(value))` for an actual Some value.
Check `result === nothing` for failure; `something(result)` unwraps a success,
and `something(result, default)` handles both outcomes with a default.
Both `f(ctx,T,x)` and `f(T,x)` rules are
supported; the context-aware form is preferred when applicable to that target.
A rule receives a non-union target: each arm of the output/request
intersection is tried before moving to the next rule. Union arm order is
unspecified. Declines continue through all eligible rules. Exceptions propagate.
If a custom rule consumes an iterator and then declines, later rules see only
the remaining items.
There is an implicit final `Py` fallback only when the requested type admits it.

### Source ordering

Registered source types form a global DAG using strict Python `issubclass`
relationships, including ABC relationships. More-specific sources precede
their ancestors. Ordering never depends on the converted object's MRO or on
Julia output-type specificity. Per-call rule selection filters this global
order without reordering it.

Independent virtual matchers `<arraystruct>`, `<arrayinterface>`,
`<array>` and `<buffer>` test the corresponding type attributes or buffer
support. A supporting registered real type precedes the protocol; protocols
precede `object`. No array protocol falsely implies buffer conformance.

Internal source priorities put Julia wrappers first, then array protocols,
then buffers, then ordinary types. Subtypes inherit the maximum ancestor
priority. Within a priority, stable topological sorting respects subtype
edges and breaks ties by source registration order. Rules on the same source
run in creation order. Incomparable array matchers use definition order:
array struct, array interface, then array. A specific ndarray rule can
override its generic protocol rules.

### Lazy resolution and diagnostics

Source names in rules and preferences use `"module:name"`, where `name` is an
attribute path (possibly dotted) starting at `sys.modules[module]`. The resolved
type and its subclasses match. For example, `"mypackage:PublicType"` works for
a public re-export of a type defined in an internal module. A private class
with the same `__module__` and `__qualname__` as that type does not match.
A bare name abbreviates a built-in: `"list"` means `"builtins:list"`, so
`prefer=("list" => PyList,)` opts into list wrappers. Aliases resolving to the
same Python type share source ordering; their rules retain creation order.
The singleton locations `"builtins:None"`, `"builtins:Ellipsis"`,
`"builtins:NotImplemented"`, `"pandas:NA"` and `"pandas:NaT"` resolve to their
objects' types. This happens during type lookup, after ordinary string
normalization: `"None"` means `"builtins:None"`, just as `"Ellipsis"` means
`"builtins:Ellipsis"`. For example,
`pyconvert(Any, x; prefer=("None" => Missing,))` converts Python None to missing.
Ellipsis and NotImplemented default to `Py` and also support `Nothing` and
`Missing`. Pandas NA and NaT default to `missing` and also support `Nothing`.
Preferences such as `"Ellipsis" => Nothing` can select these representations explicitly.
Other non-type source attributes are rejected; these five singleton locations
are explicit exceptions. Looking up a pandas singleton never imports pandas.

Optional modules are never imported merely to resolve rules or preferences.
If the module or attribute is missing, the rule stays pending. Each cache miss
checks pending names again. Once resolved, the rule retains the type identity.
Cache hits reuse the existing selection until a rule changes or a miss resolves
a pending name. Removing the last rule for a source stops its resolution.
Modules should define their relevant types and complete ABC registrations
before conversion begins. Arbitrary later `ABC.register()` mutations are
unsupported. Cached Python type identities retain owning references.

`pyconvert_rules(T,x)` lists source-matching rules in global order, including
ID, source, advertised output, scope, effective source priority and destination
eligibility. Inspection previews resolution without changing the registry
or invalidating cached conversions. The internal `PythonCall.Convert.pyconvert_preferred_type(t)`
reports the first canonical candidate, which may decline for a particular value.

```@docs
PythonCall.pyconvert_add_rule
PythonCall.PyConvertContext
PythonCall.pytryconvert
PythonCall.pyconvert_remove_rule
PythonCall.pyconvert_replace_rule
PythonCall.pyconvert_rules
```
