module ArrowExt

using PythonCall

using Arrow: Arrow

# Both directions go through the Arrow C stream interface. The stream struct is owned by
# the caller (us); the consumer moves it out before `GC.@preserve` ends.
#
# The struct's address is passed with pyarrow's `_import_from_c` and `_export_to_c`, as in
# the Arrow.jl documentation. These are not public API. The public alternative is the
# `__arrow_c_stream__` PyCapsule protocol, which would also let us import from libraries
# other than pyarrow. It is not used here because exporting through it needs a
# heap-allocated stream, a capsule destructor and a Python wrapper object.
function with_stream(f)
    stream = Ref{Arrow.CArrowArrayStream}()
    GC.@preserve stream f(Base.unsafe_convert(Ptr{Arrow.CArrowArrayStream}, stream))
end

function PythonCall.Compat._pytable_pyarrow(src; opts...)
    reader = pyimport("pyarrow").RecordBatchReader
    with_stream() do ptr
        Arrow.export_stream!(ptr, src; opts...)
        reader._import_from_c(UInt(ptr)).read_all()
    end
end

function pyconvert_rule_arrowtable(::Type{Arrow.Table}, x::Py)
    # from_stream accepts anything implementing __arrow_c_stream__
    reader = pyimport("pyarrow").RecordBatchReader.from_stream(x)
    pyconvert_return(with_stream() do ptr
        reader._export_to_c(UInt(ptr))
        Arrow.Table(ptr)
    end)
end

function __init__()
    for name in ("Table", "RecordBatch", "RecordBatchReader")
        pyconvert_add_rule(
            "pyarrow.lib:$name",
            Arrow.Table,
            pyconvert_rule_arrowtable,
            PYCONVERT_PRIORITY_CANONICAL,
        )
    end
end

end
