struct PyConvertRule
    id::Int
    source::String
    type::Type
    scope::Type
    func::Function
    check_cycles::Bool
end

# Source nodes retain their first registration position, including across replacement.
struct PyConvertSource
    name::String
    type::Py
    index::Int
    priority::Int
end
const PYCONVERT_LOCK = ReentrantLock()
const PYCONVERT_SOURCE_INDICES = Dict("builtins:object" => 1)
const PYCONVERT_NEXT_ID = Ref(0)
const PYCONVERT_PROTOCOLS = ("<arraystruct>", "<arrayinterface>", "<array>", "<buffer>")
const PYCONVERT_SINGLETONS = (
    "builtins:None", "builtins:Ellipsis", "builtins:NotImplemented",
    "pandas:NA", "pandas:NaT",
)

# Normalize at registration/context construction, rather than during dispatch.
function pyconvert_source_name(name::String)
    name in PYCONVERT_PROTOCOLS || ':' in name ? name : "builtins:" * name
end

PyConvertContext(; prefer=()) = PyConvertContext(map(p -> pyconvert_source_name(first(p)) => Val(last(p)), prefer))
const PYCONVERT_DEFAULT_CONTEXT = PyConvertContext()

struct PyConvertRegistry
    rules::Vector{PyConvertRule}
    sources::Vector{PyConvertSource}
    pending::Set{String}
    order::Vector{PyConvertRule}
    dirty::Bool
end

mutable struct PyConvertSelection
    const type::Py # Own a reference: cached pointers can never be recycled underneath us.
    const rules::Vector{Function}
    const firstfunc::Any
    const firsttarget::Type
end

# Never mutate a published registry, cache or per-target dictionary. A hit
# needs only one atomic load. Writers hold the lock only for Julia bookkeeping.
const PyConvertCache = IdDict{Type,Dict{C.PyPtr,PyConvertSelection}}
# A single reference fits in an atomic pointer even though the snapshot
# contains multiple fields. Its contents are fixed after construction.
mutable struct PyConvertSnapshot
    const registry::PyConvertRegistry
    const cache::PyConvertCache
    const last_key::Type
    const last_selection::Union{Nothing,PyConvertSelection}
end
mutable struct PyConvertState
    @atomic snapshot::PyConvertSnapshot
end
const PYCONVERT_STATE = PyConvertState(PyConvertSnapshot(
    PyConvertRegistry(PyConvertRule[], [PyConvertSource("builtins:object", PyNULL, 1, 0)],
                      Set(["builtins:object"]), PyConvertRule[], true),
    PyConvertCache(),
    Union{},
    nothing,
))
pyconvert_snapshot() = @atomic :acquire PYCONVERT_STATE.snapshot

function pyconvert_publish!(registry, cache=PyConvertCache(), key=Union{}, selection=nothing)
    @atomic :release PYCONVERT_STATE.snapshot = PyConvertSnapshot(registry, cache, key, selection)
end

function pyconvert_invalidate!()
    lock(PYCONVERT_LOCK) do
        reg = pyconvert_snapshot().registry
        pyconvert_publish!(PyConvertRegistry(reg.rules, reg.sources, reg.pending, PyConvertRule[], true))
    end
end

# Retain the first registration position, but release inactive source types
# and stop resolving their names when their last rule disappears.
function pyconvert_update!(rules)
    previous = pyconvert_snapshot().registry
    names = Set(r.source for r in rules)
    push!(names, "builtins:object")
    sources = filter(s -> s.name in names, previous.sources)
    for s in sources
        delete!(names, s.name)
    end
    for r in rules
        r.source in names || continue
        delete!(names, r.source)
        index = get!(PYCONVERT_SOURCE_INDICES, r.source, length(PYCONVERT_SOURCE_INDICES)+1)
        push!(sources, PyConvertSource(r.source, PyNULL, index, 0))
    end
    pending = Set{String}(s.name for s in sources if pyisnull(s.type) && !(s.name in PYCONVERT_PROTOCOLS))
    pyconvert_publish!(PyConvertRegistry(rules, sources, pending, PyConvertRule[], true))
end

function pyconvert_validate_rule(T, scope)
    T <: scope || throw(ArgumentError("rule output $T must be a subtype of scope $scope"))
    T !== Any && Py <: T && throw(ArgumentError("Py is reserved for identity conversion and fallback"))
end

"""
    pyconvert_add_rule(source, T, f; scope=T) -> id

Register a new rule. Source names use `"module:name"` (or just `"name"` for
builtins). Resolution lazily looks up attributes, including dotted paths, in
loaded modules; names need not match the type's __module__ or __qualname__.
A rule must have T <: scope. Only request arms within scope are intersected
with T. Py is reserved for identity and fallback. Own the source for scope=Any,
or own the destination scope. Rules return nothing to decline, a value to succeed,
or Some(value) to explicitly succeed (required for a successful nothing/Some).
Functions may accept `(ctx, T, x)` or `(T, x)`; the former is preferred.
"""
function pyconvert_add_rule(source::String, T::Type, f::Function; scope::Type=T)
    pyconvert_register(source, T, f, scope; check_cycles=true)
end

# Only built-in rules known to terminate without following object references
# can opt out. User rules, including replacements, are guarded by default.
function pyconvert_add_leaf_rule(source::String, T::Type, f::Function; scope::Type=T)
    pyconvert_register(source, T, f, scope; check_cycles=false)
end

function pyconvert_register(source, T, f, scope; check_cycles::Bool)
    pyconvert_validate_rule(T, scope)
    source = pyconvert_source_name(source)
    lock(PYCONVERT_LOCK) do
        id = (PYCONVERT_NEXT_ID[] += 1)
        rules = copy(pyconvert_snapshot().registry.rules)
        push!(rules, PyConvertRule(id, source, T, scope, f, check_cycles))
        pyconvert_update!(rules)
        id
    end
end

"""Remove a conversion rule by ID. Unknown IDs throw KeyError."""
function pyconvert_remove_rule(id::Integer)
    lock(PYCONVERT_LOCK) do
        rules = copy(pyconvert_snapshot().registry.rules)
        i = findfirst(r -> r.id == id, rules)
        i === nothing && throw(KeyError(id))
        deleteat!(rules, i)
        pyconvert_update!(rules)
    end
    nothing
end

"""Replace a rule, preserving its ID and creation position."""
function pyconvert_replace_rule(id::Integer, source::String, T::Type, f::Function; scope::Type=T)
    lock(PYCONVERT_LOCK) do
        rules = copy(pyconvert_snapshot().registry.rules)
        i = findfirst(r -> r.id == id, rules)
        i === nothing && throw(KeyError(id))
        pyconvert_validate_rule(T, scope)
        rules[i] = PyConvertRule(id, pyconvert_source_name(source), T, scope, f, true)
        pyconvert_update!(rules)
        id
    end
end

# Rule results only need a wrapper when the successful value is ambiguous.
# The same encoding is used for normalized public pytryconvert results.
@inline pyconvert_return(x) = x
@inline pyconvert_return(x::Union{Nothing,Some}) = Some(x)
@inline pyconvert_unconverted() = nothing
@inline pyconvert_isunconverted(x) = x === nothing
@inline pyconvert_result(::Type{T}, x::Some) where T = something(x)::T
@inline pyconvert_result(x::Some) = something(x)
@inline pyconvert_result(::Type{T}, x) where T = x::T
@inline pyconvert_result(x) = x
function _pyconvert_returntype(T::Type)
    T === Any && return Any
    T === Union{} && return Nothing
    T isa Union && return Union{_pyconvert_returntype(T.a),_pyconvert_returntype(T.b)}
    T <: Nothing && return Union{Nothing,Some{Nothing}}
    if T <: Some
        return isconcretetype(T) ? Union{Nothing,Some{T}} : Union{Nothing,Some{<:T}}
    end
    Union{Nothing,T}
end
@generated pyconvert_returntype(::Type{T}) where T = QuoteNode(_pyconvert_returntype(T))
# Avoid allocating an escaping Some for every element of an inferred container.
# Public/rule results wrap only ambiguous successes. Dispatch uses this private
# sentinel, with an escape for values that happen to use our internal types.
struct PyConvertFailure end
struct PyConvertEscape{T}
    value::T
end
const PYCONVERT_FAILED = PyConvertFailure()
@inline pyconvert_pack(x) = x isa Union{PyConvertFailure,PyConvertEscape} ? PyConvertEscape(x) : x
@inline pyconvert_unpack(x) = x
@inline pyconvert_unpack(x::PyConvertEscape) = x.value
# Check before returning across the dispatch boundary, so a concrete bits value
# can use Julia's inferred return convention instead of being boxed as Any.
@inline function pyconvert_check_raw(::Type{T}, x) where T
    x === PYCONVERT_FAILED && return PYCONVERT_FAILED
    T === Any ? x : pyconvert_pack(pyconvert_unpack(x)::T)
end
@inline pyconvert_raw(::Nothing) = PYCONVERT_FAILED
@inline pyconvert_raw(x::Some) = pyconvert_pack(something(x))
@inline pyconvert_raw(x) = pyconvert_pack(x)
@inline function pyconvert_raw(::Type{T}, x) where T
    x === nothing && return PYCONVERT_FAILED
    value = x isa Some ? something(x) : x
    pyconvert_pack(value::T)
end

pyconvert_tryconvert(::Type{T}, x::T) where T = pyconvert_return(x)
function pyconvert_tryconvert(::Type{T}, x) where T
    try
        pyconvert_return(convert(T, x)::T)
    catch exc
        # Expected numeric/representation failures only. User errors propagate.
        (exc isa Union{InexactError,OverflowError} ||
         (exc isa MethodError && exc.f === convert)) || rethrow()
        nothing
    end
end

pyconvert_typename(t::Py) = "$(pygetattr(t, "__module__", "<unknown>")):$(pygetattr(t, "__qualname__", "<unknown>"))"
function pyconvert_protocol(name, t::Py)
    name == "<buffer>" && return C.PyType_CheckBuffer(t)
    name == "<array>" && return pyhasattr(t, "__array__")
    name == "<arrayinterface>" && return pyhasattr(t, "__array_interface__")
    name == "<arraystruct>" && return pyhasattr(t, "__array_struct__")
    false
end

# Never import optional modules as a side effect of conversion.
function pyconvert_resolve(name::String)
    name = pyconvert_source_name(name)
    parts = split(name, ':'; limit=2)
    length(parts) == 2 || throw(ArgumentError("invalid Python source name: $name"))
    m = pygetitem(pyimport("sys").modules, parts[1], PyNULL)
    pyisnull(m) && return PyNULL
    for part in split(parts[2], '.')
        m = pygetattr(m, part, PyNULL)
        pyisnull(m) && return PyNULL
    end
    name in PYCONVERT_SINGLETONS && return pytype(m)
    pyisinstance(m, pybuiltins.type) || throw(ArgumentError("$name is not a Python type"))
    m
end
function pyconvert_prepare(registry, encountered)
    sources = registry.sources
    pending = registry.pending
    for (i, s) in enumerate(sources)
        s.name in pending || continue
        t = pyconvert_resolve(s.name)
        # Types made with exec need not be exported by their named module.
        # Resolve registered real ancestors by identity, without using MRO order.
        if pyisnull(t)
            for base in encountered.__mro__
                if pyconvert_typename(base) == s.name
                    t = base
                    break
                end
            end
        end
        pyisnull(t) && continue
        if sources === registry.sources
            sources = copy(sources)
            pending = copy(pending)
        end
        sources[i] = PyConvertSource(s.name, t, s.index, 0)
        delete!(pending, s.name)
    end
    !registry.dirty && sources === registry.sources && return registry
    active = filter(s -> !(s.name in pending), sources)
    order = pyconvert_order!(active, registry.rules)
    # The source records are immutable. Keep pending sources for later misses.
    append!(active, filter(s -> s.name in pending, sources))
    PyConvertRegistry(registry.rules, active, pending, order, false)
end

function pyconvert_subtype(a::PyConvertSource, b::PyConvertSource)
    a === b && return false
    av, bv = a.name in PYCONVERT_PROTOCOLS, b.name in PYCONVERT_PROTOCOLS
    av && return !bv && b.name == "builtins:object"
    bv && return pyconvert_protocol(b.name, a.type)
    pyissubclass(a.type, b.type) && !pyissubclass(b.type, a.type)
end

# Stable Kahn ordering. All strict subtype edges participate, not just MRO edges.
function pyconvert_toposort(edges, priorities, indices)
    remaining = collect(eachindex(priorities))
    order = Int[]
    while !isempty(remaining)
        ready = filter(i -> !any(j -> edges[j,i], remaining), remaining)
        isempty(ready) && error("cyclic pyconvert source relationships")
        i = first(sort!(ready; by=i -> (-priorities[i], indices[i])))
        push!(order, i)
        deleteat!(remaining, findfirst(==(i), remaining))
    end
    order
end
function pyconvert_order!(sources, rules)
    edges = [pyconvert_subtype(a,b) for a in sources, b in sources]
    priorities = [s.name == "juliacall:JlBase" ? 30 :
                  s.name == "<buffer>" ? 10 : s.name in PYCONVERT_PROTOCOLS ? 20 : 0 for s in sources]
    # Public re-exports are the same source type, including its built-in priority.
    for i in eachindex(sources), j in eachindex(sources)
        if !pyisnull(sources[i].type) && pyis(sources[i].type,sources[j].type)
            priorities[i] = max(priorities[i],priorities[j])
        end
    end
    # Propagate maximum priority from every ancestor to every descendant.
    for _ in eachindex(sources), i in eachindex(sources), j in eachindex(sources)
        edges[i,j] && (priorities[i] = max(priorities[i], priorities[j]))
    end
    order = pyconvert_toposort(edges, priorities, [s.index for s in sources])
    ordered = PyConvertRule[]
    emitted = Set{String}()
    for i in order
        s = sources[i]
        sources[i] = PyConvertSource(s.name, s.type, s.index, priorities[i])
        sources[i].name in emitted && continue
        aliases = [s.name for s in sources if s.name == sources[i].name ||
            (!pyisnull(s.type) && !pyisnull(sources[i].type) && pyis(s.type,sources[i].type))]
        union!(emitted,aliases)
        append!(ordered, filter(r -> r.source in aliases, rules))
    end
    ordered
end

# Filter request arms before intersecting with the output. A broad arm cannot
# borrow another arm's opt-in to a narrower scope.
function pyconvert_scoped_request(R, scope)
    R isa Union && return Union{pyconvert_scoped_request(R.a, scope), pyconvert_scoped_request(R.b, scope)}
    R <: scope && R !== Py ? R : Union{}
end
function pyconvert_targets(r, R)
    request = pyconvert_scoped_request(R, r.scope)
    targets = Utils.explode_union(typeintersect(r.type, request))
    filter!(T -> T !== Py, targets)
end
pyconvert_eligible(r, R) = !isempty(pyconvert_targets(r, R))

function pyconvert_matches(registry, name, t)
    name in PYCONVERT_PROTOCOLS && return pyconvert_protocol(name,t)
    s = findfirst(s -> s.name == name, registry.sources)
    s === nothing && return (u = pyconvert_resolve(name); !pyisnull(u) && pyissubclass(t,u))
    u = registry.sources[s].type
    pyisnull(u) && (u = pyconvert_resolve(name))
    !pyisnull(u) && pyissubclass(t,u)
end

# Track only the current path. A sibling can refer to the same object, and a
# named tuple can legitimately convert itself to a Tuple for its field values.
struct PyConvertFrame
    ptr::C.PyPtr
    target::Type
end
const PYCONVERT_PATH = Utils.OncePerTask{Vector{PyConvertFrame}}(Vector{PyConvertFrame})

function pyconvert_guard(::Type{T}, rule) where T
    function guarded(ctx, x::Py)
        path = PYCONVERT_PATH()
        ptr = getptr(x)
        for frame in path
            if frame.ptr === ptr && frame.target === T
                error("cyclic Python object encountered while converting to Julia '$T'")
            end
        end
        # Keep the object alive while its address is on the stack.
        Base.GC.@preserve x begin
            push!(path, PyConvertFrame(ptr, T))
            try
                rule(ctx, x)
            finally
                pop!(path)
            end
        end
    end
end

# A collection of scalar values cannot contain itself. Only make this
# deduction for our own collection rules, never for a user-supplied function.
const PYCONVERT_LEAF_VALUE = Union{Bool,Int,Float64,String,Py,Nothing,Missing}
const PYCONVERT_LEAF_COLLECTION = Union{
    Vector{<:PYCONVERT_LEAF_VALUE},
    Set{<:PYCONVERT_LEAF_VALUE},
    Tuple{Vararg{PYCONVERT_LEAF_VALUE}},
    Pair{<:PYCONVERT_LEAF_VALUE,<:PYCONVERT_LEAF_VALUE},
}
function pyconvert_check_cycles(r::PyConvertRule, T)
    r.check_cycles || return false
    if r.func === pyconvert_rule_iterable
        return !(T <: PYCONVERT_LEAF_COLLECTION)
    elseif r.func === pyconvert_rule_mapping
        return !(T <: Dict{<:PYCONVERT_LEAF_VALUE,<:PYCONVERT_LEAF_VALUE})
    end
    true
end

# Closures capture the calling convention once, for this context and target type.
function pyconvert_fix(ctx, ::Type{T}, f) where T
    if applicable(f, ctx, T, PyNULL)
        (ctx, x) -> pyconvert_raw(T,f(ctx,T,x))
    else
        (ctx, x) -> pyconvert_raw(T,f(T,x))
    end
end
pyconvert_cache_key(ctx, ::Type{R}) where R = Tuple{typeof(ctx),Type{R}}

function pyconvert_lookup(snapshot, ctx, ::Type{R}, tptr) where R
    key = pyconvert_cache_key(ctx, R)
    # Repeated scalar conversions usually use the same selection as the last
    # miss. Its owning reference keeps this pointer valid for the snapshot.
    if snapshot.last_key === key
        selection = snapshot.last_selection::PyConvertSelection
        getptr(selection.type) == tptr && return selection
    end
    cache = get(snapshot.cache, key, nothing)
    cache === nothing ? nothing : get(cache, tptr, nothing)
end

function pyconvert_select(registry, ctx, R, t)
    rules = Function[]
    firstfunc, firsttarget = nothing, Union{}
    for r in registry.order
        targets = pyconvert_targets(r, R)
        isempty(targets) && continue
        pyconvert_matches(registry, r.source, t) || continue
        for T in targets
            rule = pyconvert_fix(ctx, T, r.func)
            if pyconvert_check_cycles(r, T)
                rule = pyconvert_guard(T, rule)
            elseif isempty(rules)
                firstfunc, firsttarget = r.func, T
            end
            push!(rules, rule)
        end
    end
    PyConvertSelection(t, rules, firstfunc, firsttarget)
end

function pyconvert_selection(ctx, ::Type{R}, tptr) where R
    snapshot = pyconvert_snapshot()
    selection = pyconvert_lookup(snapshot, ctx, R, tptr)
    selection === nothing ? pyconvert_miss(snapshot, ctx, R, tptr) : selection
end

function pyconvert_miss(snapshot, ctx, R, tptr)
    t = pynew(incref(tptr))
    key = pyconvert_cache_key(ctx, R)
    while true
        # Python attribute access and subclass checks may call back into Julia.
        # Build outside the lock, then retry if the registry changed meanwhile.
        registry = pyconvert_prepare(snapshot.registry, t)
        selection = pyconvert_select(registry, ctx, R, t)
        lock(PYCONVERT_LOCK)
        try
            current = pyconvert_snapshot()
            if current.registry !== snapshot.registry
                snapshot = current
                continue
            end
            cache = registry === current.registry ? copy(current.cache) : PyConvertCache()
            entries = haskey(cache, key) ? copy(cache[key]) : Dict{C.PyPtr,PyConvertSelection}()
            entries[tptr] = selection
            cache[key] = entries
            pyconvert_publish!(registry, cache, key, selection)
            return selection
        finally
            unlock(PYCONVERT_LOCK)
        end
    end
end

# Direct calls only when the cache proves this is the first selected rule and
# target. Registry mutations clear the proof together with the selected rules.
@inline function pyconvert_first(ctx, ::Type{T}, x, selection) where T
    f = selection.firstfunc
    if selection.firsttarget === T
        if T === Int || T === BigInt || T === Integer
            f === pyconvert_rule_int && return pyconvert_check_raw(T,pyconvert_rule_int_raw(T,x))
        elseif T === Float64
            f === pyconvert_rule_float && return pyconvert_check_raw(T,pyconvert_raw(pyconvert_rule_float(T,x)))
        elseif T === Bool
            f === pyconvert_rule_bool && return pyconvert_check_raw(T,pyconvert_raw(pyconvert_rule_bool(T,x)))
        elseif T === String
            f === pyconvert_rule_str && return pyconvert_check_raw(T,pyconvert_raw(pyconvert_rule_str(T,x)))
        elseif T === Nothing
            f === pyconvert_rule_none && return nothing
        end
    end
    pyconvert_check_raw(T,@pyregionbreak(selection.rules[1](ctx,x)))
end

function pytryconvert_plain(ctx, ::Type{T}, x::Py) where T
    T === Py && return x
    selection = pyconvert_selection(ctx,T,C.Py_Type(x))
    if !isempty(selection.rules)
        ans = pyconvert_first(ctx,T,x,selection)
        ans === PYCONVERT_FAILED || return ans
        for i in 2:length(selection.rules)
            ans = @pyregionbreak(selection.rules[i](ctx,x))
            ans === PYCONVERT_FAILED || return pyconvert_check_raw(T, ans)
        end
    end
    Py <: T ? x : PYCONVERT_FAILED
end
pyconvert_preference_type(::Val{T}) where T = T
function pytryconvert_raw(ctx::PyConvertContext, ::Type{T}, x_) where T
    x = Py(x_)
    T === Py && return x
    for (source, preferred) in ctx.prefer
        pyconvert_matches(pyconvert_snapshot().registry, source, pytype(x)) || continue
        Q = typeintersect(T,pyconvert_preference_type(preferred))
        Q === Union{} && continue
        ans = pytryconvert_plain(ctx,Q,x)
        ans === PYCONVERT_FAILED || return ans
    end
    pytryconvert_plain(ctx,T,x)
end
"""
    pytryconvert(T, x; prefer=())
    pytryconvert(ctx::PyConvertContext, T, x)

Return `nothing` on decline and otherwise the converted value directly, except
successful `nothing` and `Some` values are wrapped in `Some`. After checking for
failure, `something(result)` recovers the successful value, which is a `T`.
Exceptions from conversion rules propagate.
"""
function pytryconvert(ctx::PyConvertContext, ::Type{T}, x) where T
    @pyregion begin
        ans = pytryconvert_raw(ctx,T,x)
        ans === PYCONVERT_FAILED && return nothing
        pyconvert_return(pyconvert_unpack(ans)::T)::pyconvert_returntype(T)
    end
end
pytryconvert(::Type{T}, x; prefer=()) where T = pytryconvert(PyConvertContext(;prefer),T,x)

# Inspection previews the same resolution as a miss, without invalidating
# existing selections or publishing newly resolved aliases.
function pyconvert_inspect_registry(R, t)
    snapshot = pyconvert_snapshot()
    hit = pyconvert_lookup(snapshot, PYCONVERT_DEFAULT_CONTEXT, R, getptr(t))
    hit === nothing ? pyconvert_prepare(snapshot.registry, t) : snapshot.registry
end

"""Inspect source-matching rules in global order, including destination eligibility."""
function pyconvert_rules(R::Type, x)
    @pyregion begin
        t = pytype(Py(x))
        registry = pyconvert_inspect_registry(R, t)
        [(; r.id, r.source, output=r.type, r.scope,
            priority=only(s.priority for s in registry.sources if s.name == r.source),
            order=i, eligible=pyconvert_eligible(r, R))
         for (i, r) in enumerate(registry.order) if pyconvert_matches(registry, r.source, t)]
    end
end
function pyconvert_preferred_type(t::Py)
    @pyregion begin
        registry = pyconvert_inspect_registry(Any, t)
        for r in registry.order
            pyconvert_eligible(r, Any) && pyconvert_matches(registry, r.source, t) && return r.type
        end
        Py
    end
end

"""
    @pyconvert(T, x, [onfail])
    @pyconvert(ctx, T, x, onfail)

Convert a child in a rule, returning failure from the rule unless onfail is given.
"""
macro pyconvert(args...)
    if length(args) == 4
        ctx,T,x,onfail = args
    else
        T,x = args[1:2]
        ctx = :($PYCONVERT_DEFAULT_CONTEXT)
        onfail = length(args)==3 ? args[3] : :(return nothing)
    end
    quote
        @pyregion begin
            target = $(esc(T))
            ans = pytryconvert($(esc(ctx)),target,$(esc(x)))
            ans === nothing ? $(esc(onfail)) : pyconvert_result(target,ans)
        end
    end
end

"""
    pyconvert(T, x, [default]; prefer=())
    pyconvert(ctx::PyConvertContext, T, x, [default])

Convert to T, preferring native containers. Source-specific preferences run in
order before ordinary conversion. Failure throws, or returns default if supplied.
"""
function pyconvert(ctx::PyConvertContext, ::Type{T}, x) where T
    @pyregion begin
        ans = pytryconvert_raw(ctx,T,x)
        ans === PYCONVERT_FAILED && error("cannot convert Python object to Julia '$T'")
        pyconvert_unpack(ans)::T
    end
end
function pyconvert(ctx::PyConvertContext, ::Type{T}, x, default) where T
    @pyregion begin
        ans = pytryconvert_raw(ctx,T,x)
        ans === PYCONVERT_FAILED ? default : pyconvert_unpack(ans)::T
    end
end
pyconvert(::Type{T}, x; prefer=()) where T = pyconvert(PyConvertContext(;prefer),T,x)
pyconvert(::Type{T}, x, default; prefer=()) where T = pyconvert(PyConvertContext(;prefer),T,x,default)
function pyconvertarg(::Type{T}, x, name) where T
    @autopy x @pyconvert T x_ begin
        errset(pybuiltins.TypeError,"Cannot convert argument '$name' to a Julia '$T'")
        pythrow()
    end
end

function init_pyconvert()
    pyimport("numbers")
    pyimport("collections.abc")
    pyimport("io")
    pyconvert_add_leaf_rule("builtins:None", Nothing, pyconvert_rule_none; scope=Any)
    pyconvert_add_leaf_rule("builtins:bool", Bool, pyconvert_rule_bool; scope=Any)
    pyconvert_add_leaf_rule("builtins:float", Float64, pyconvert_rule_float; scope=Any)
    pyconvert_add_leaf_rule(
        "builtins:complex",
        Complex{Float64},
        pyconvert_rule_complex;
        scope = Any,
    )
    pyconvert_add_leaf_rule("numbers:Integral", Integer, pyconvert_rule_int; scope=Any)
    pyconvert_add_leaf_rule("builtins:str", String, pyconvert_rule_str; scope=Any)
    pyconvert_add_leaf_rule(
        "builtins:bytes",
        Base.CodeUnits{UInt8,String},
        pyconvert_rule_bytes;
        scope = Any,
    )
    pyconvert_add_leaf_rule(
        "builtins:range",
        StepRange{<:Integer,<:Integer},
        pyconvert_rule_range;
        scope = Any,
    )
    pyconvert_add_leaf_rule(
        "numbers:Rational",
        Rational{<:Integer},
        pyconvert_rule_fraction;
        scope = Any,
    )
    pyconvert_add_rule("builtins:tuple", NamedTuple, pyconvert_rule_iterable; scope=Any)
    pyconvert_add_rule("builtins:tuple", Tuple, pyconvert_rule_iterable; scope=Any)
    pyconvert_add_leaf_rule("datetime:datetime", DateTime, pyconvert_rule_datetime; scope=Any)
    pyconvert_add_leaf_rule("datetime:date", Date, pyconvert_rule_date; scope=Any)
    pyconvert_add_leaf_rule("datetime:time", Time, pyconvert_rule_time; scope=Any)
    pyconvert_add_leaf_rule(
        "datetime:timedelta",
        Microsecond,
        pyconvert_rule_timedelta;
        scope = Any,
    )
    pyconvert_add_leaf_rule(
        "builtins:BaseException",
        PyException,
        pyconvert_rule_exception;
        scope = Any,
    )

    pyconvert_add_leaf_rule("builtins:None", Missing, pyconvert_rule_none)
    for source in ("builtins:Ellipsis", "builtins:NotImplemented")
        pyconvert_add_leaf_rule(source, Nothing, pyconvert_rule_none)
        pyconvert_add_leaf_rule(source, Missing, pyconvert_rule_none)
    end
    pyconvert_add_leaf_rule("builtins:bool", Number, pyconvert_rule_bool)
    # Real/Complex ABC membership does not promise lossless __float__/__complex__.
    # Integral and Rational sources have their own exact representation rules.
    pyconvert_add_leaf_rule("builtins:float", Number, pyconvert_rule_float)
    pyconvert_add_leaf_rule("builtins:float", Nothing, pyconvert_rule_float)
    pyconvert_add_leaf_rule("builtins:float", Missing, pyconvert_rule_float)
    pyconvert_add_leaf_rule("builtins:complex", Number, pyconvert_rule_complex)
    pyconvert_add_leaf_rule("numbers:Integral", Number, pyconvert_rule_int)
    pyconvert_add_leaf_rule("builtins:str", Symbol, pyconvert_rule_str)
    pyconvert_add_leaf_rule("builtins:str", Char, pyconvert_rule_str)
    pyconvert_add_leaf_rule("builtins:bytes", Vector{UInt8}, pyconvert_rule_bytes)
    pyconvert_add_leaf_rule(
        "builtins:range",
        UnitRange{<:Integer},
        pyconvert_rule_range;
        scope = AbstractRange,
    )
    pyconvert_add_leaf_rule("numbers:Rational", Number, pyconvert_rule_fraction)
    pyconvert_add_rule("builtins:tuple", Pair, pyconvert_rule_iterable)
    pyconvert_add_rule("collections.abc:Sequence", Vector, pyconvert_rule_iterable; scope=Any)
    pyconvert_add_rule("collections.abc:Sequence", Tuple, pyconvert_rule_iterable)
    pyconvert_add_rule("collections.abc:Set", Set, pyconvert_rule_iterable; scope=Any)
    pyconvert_add_rule("collections.abc:Mapping", Dict, pyconvert_rule_mapping; scope=Any)
    pyconvert_add_leaf_rule(
        "datetime:timedelta",
        Millisecond,
        pyconvert_rule_timedelta,
    )
    pyconvert_add_leaf_rule("datetime:timedelta", Second, pyconvert_rule_timedelta)
    pyconvert_add_leaf_rule("datetime:timedelta", Nanosecond, pyconvert_rule_timedelta)

    # Independent protocol matchers retain their definition-order precedence.
    for source in PYCONVERT_PROTOCOLS
        pyconvert_add_rule(source, Array, pyconvert_rule_array; scope=Any)
    end
end

# Wrap calls this after registering explicit PyArray rules. Within each protocol
# source, wrapper requests must try those before the generic AbstractArray rule.
function init_pyconvert_array_fallbacks()
    for source in PYCONVERT_PROTOCOLS
        pyconvert_add_rule(source, AbstractArray, pyconvert_rule_array)
    end
end
