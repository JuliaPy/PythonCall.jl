asvector(x::AbstractVector) = x
asvector(x) = collect(x)

"""
    pytable(src, format=:pandas; ...)

Construct a Python table from the Tables.jl-compatible table `src`.

The `format` controls the type of the resulting table, and is one of:
- `:pandas`: A `pandas.DataFrame`. Keyword arguments are passed to the `DataFrame` constructor.
- `:pyarrow`: A `pyarrow.Table`. Requires Arrow.jl to be loaded. Keyword arguments are
  passed to `Arrow.export_stream!`.
- `:columns`: A `dict` mapping column names to columns.
- `:rows`: A `list` of rows, which are `namedtuple`s.
- `:rowdicts`: A `list` of rows, which are `dict`s.
"""
function pytable(src, format = :pandas; opts...)
    format = Symbol(format)
    if format == :pandas
        _pytable_pandas(src; opts...)
    elseif format == :pyarrow
        applicable(_pytable_pyarrow, src) ||
            error("pytable(src, :pyarrow) requires Arrow.jl (v3 or later) to be loaded")
        _pytable_pyarrow(src; opts...)
    elseif format == :columns
        _pytable_columns(src)
    elseif format == :rows
        _pytable_rows(src)
    elseif format == :rowdicts
        _pytable_rowdicts(src)
    else
        error("invalid format")
    end
end

function _pytable_columns(src, cols = Tables.columns(src))
    pydict(
        pystr(String(n)) => asvector(Tables.getcolumn(cols, n)) for
        n in Tables.columnnames(cols)
    )
end

function _pytable_rows(src, rows = Tables.rows(src))
    names = Tables.columnnames(rows)
    t = pyimport("collections" => "namedtuple")(
        "Row",
        pylist(pystr(string(n)) for n in names),
    )
    pylist(t(map(n -> Tables.getcolumn(row, n), names)...) for row in rows)
end

function _pytable_rowdicts(src, rows = Tables.rows(src))
    names = Tables.columnnames(rows)
    pynames = [pystr(string(n)) for n in names]
    pylist(
        pydict(p => Tables.getcolumn(row, n) for (n, p) in zip(names, pynames)) for
        row in rows
    )
end

# implemented in ext/ArrowExt.jl
function _pytable_pyarrow end

aspandasvector(x) = asvector(x)

function _pytable_pandas(src, cols = Tables.columns(src); opts...)
    pyimport("pandas").DataFrame(
        pydict(
            pystr(string(n)) => aspandasvector(Tables.getcolumn(cols, n)) for
            n in Tables.columnnames(cols)
        );
        opts...,
    )
end
