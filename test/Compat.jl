@testitem "gui" setup=[Setup] begin
    @testset "fix_qt_plugin_path" begin
        @test PythonCall.fix_qt_plugin_path() isa Bool
        # second time is a no-op
        @test PythonCall.fix_qt_plugin_path() === false
    end
    @testset "event_loop_on/off" begin
        @testset "$g" for g in [:pyqt4, :pyqt5, :pyside, :pyside2, :pyside6, :gtk, :gtk3, :wx]
            # TODO: actually test the various GUIs somehow?
            if Setup.devdeps && g == :pyside6
                # pyside6 is installed as a dev dependency
                # AND it's a dependency of matplotlib, which is also a dev dependency
                # broken on mac - error "ModuleNotFoundError: No module named
                # 'shiboken6.Shiboken'" when importing pyside6
                @test PythonCall.event_loop_on(g) isa Timer skip=Sys.isapple()
            else
                @test_throws PyException PythonCall.event_loop_on(g)
            end
            @test PythonCall.event_loop_off(g) === nothing
        end
    end
    @testset "matplotlib issue 676" begin
        if Setup.devdeps
            plt = pyimport("matplotlib.pyplot")
            @test plt.get_backend() isa Py
        end
    end
end

@testitem "ipython" begin
    @testset "PythonDisplay" begin
        sys = pyimport("sys")
        io = pyimport("io")
        pystdout = sys.stdout
        fp = sys.stdout = io.StringIO()
        try
            d = PythonCall.Compat.PythonDisplay()
            @test display(d, 123) === nothing
            fp.seek(0)
            @test pyconvert(String, fp.read()) == "123\n"
        finally
            sys.stdout = pystdout
        end
    end
    @testset "IPythonDisplay" begin
        # TODO
    end
end

@testitem "multimedia" begin
    # TODO
end

@testitem "PyCall.jl" begin
    if (get(ENV, "CI", "") != "") && (ENV["JULIA_PYTHONCALL_EXE"] == "python") && !PythonCall.C.CTX.is_free_threaded
        # Only run this test when we can guarantee PyCall and PythonCall are using the
        # same Python. Currently this only runs in CI, and if PythonCall is using the
        # system Python installation. Also PyCall is not compatible with free-threaded
        # python so we skip this too.
        using PyCall
        # Check they are indeed using the same Python.
        @test Base.get_extension(PythonCall, :PyCallExt).SAME[]
        # Check we can round-trip and object PythonCall -> PyCall -> PythonCall and
        # have the same identical Python object afterward.
        x1 = pylist()::Py
        x2 = PyCall.PyObject(x1)::PyCall.PyObject
        x3 = Py(x2)::Py
        @test pyis(x3, x1)
    else
        @warn "Skipping PyCall.jl tests."
    end
end

@testitem "Serialization.jl" begin
    using Serialization
    @testset "Py" begin
        for x in Py[
            Py(123),
            Py(1.23),
            Py("hello"),
            pylist([1, 2, 3]),
            pytuple([1, 2, 3]),
            Py(nothing),
            Py([1, 2, 3]),
            Py(:hello),
        ]
            io = IOBuffer()
            serialize(io, x)
            seekstart(io)
            y = deserialize(io)
            @test y isa Py
            @test pyis(pytype(x), pytype(y))
            @test pyeq(Bool, x, y)
        end
    end
    @testset "PyException" begin
        for e in Py[pybuiltins.ValueError("hello")]
            io = IOBuffer()
            x = PyException(e)
            serialize(io, x)
            seekstart(io)
            y = deserialize(io)
            @test y isa PyException
            @test pyeq(Bool, y.t, x.t)
            @test pyeq(Bool, y.v.args, x.v.args)
        end
    end
end

@testitem "Tables.jl" setup=[Setup] begin
    @testset "pytable" begin
        x = (x = [1, 2, 3], y = ["a", "b", "c"])
        # pandas
        if Setup.devdeps
            y = pytable(x, :pandas)
            @test pyeq(Bool, pytype(y), pyimport("pandas").DataFrame)
        end
        # columns
        y = pytable(x, :columns)
        @test pyeq(Bool, y, pydict(x = [1, 2, 3], y = ["a", "b", "c"]))
        # rows
        y = pytable(x, :rows)
        @test pyeq(Bool, y, pylist([(1, "a"), (2, "b"), (3, "c")]))
        @test all(pyisinstance(y.x, pybuiltins.int) for y in y)
        @test all(pyisinstance(y.y, pybuiltins.str) for y in y)
        # rowdicts
        y = pytable(x, :rowdicts)
        @test pyeq(
            Bool,
            y,
            pylist([
                pydict(x = 1, y = "a"),
                pydict(x = 2, y = "b"),
                pydict(x = 3, y = "c"),
            ]),
        )
    end
end

@testitem "Arrow.jl" setup=[Setup] begin
    using Arrow
    if Setup.devdeps
        pa = pyimport("pyarrow")
        @testset "pytable" begin
            x = (x = [1, 2, 3], y = ["a", missing, "c"], z = [[1.0], Float64[], [2.0, 3.0]])
            y = pytable(x, :pyarrow)
            @test pyisinstance(y, pa.Table)
            @test pyeq(Bool, y.column_names, pylist(["x", "y", "z"]))
            @test pyeq(Bool, y.column("x").to_pylist(), pylist([1, 2, 3]))
            @test pyeq(Bool, y.column("y").to_pylist(), pylist(["a", nothing, "c"]))
            @test pyconvert(Vector{Vector{Float64}}, y.column("z").to_pylist()) == x.z
            y.validate(full = true)
            # keyword arguments are passed to Arrow
            y = pytable((x = ["a", "b", "a"],), :pyarrow; dictencode = true)
            @test pytruth(pa.types.is_dictionary(y.schema.field("x").type))
        end
        @testset "pyconvert" begin
            x = pa.table(
                pydict(
                    x = pa.array(pylist([1, 2, nothing])),
                    y = pa.array(pylist(["a", nothing, "c"])),
                    z = pa.array(pylist(["u", "v", "u"])).dictionary_encode(),
                ),
            )
            y = pyconvert(Arrow.Table, x)
            @test y isa Arrow.Table
            @test isequal(collect(y.x), [1, 2, missing])
            @test isequal(collect(y.y), ["a", missing, "c"])
            @test collect(y.z) == ["u", "v", "u"]
            # record batches and readers
            @test isequal(
                collect(pyconvert(Arrow.Table, x.to_batches()[0]).x),
                [1, 2, missing],
            )
            @test isequal(collect(pyconvert(Arrow.Table, x.to_reader()).x), [1, 2, missing])
            # multiple batches
            y = pyconvert(Arrow.Table, pa.concat_tables(pylist([x, x])))
            @test isequal(collect(y.x), [1, 2, missing, 1, 2, missing])
            # empty
            @test isempty(pyconvert(Arrow.Table, x.slice(0, 0)).x)
            # Arrow.Table is the canonical conversion
            @test pyconvert(Any, x) isa Arrow.Table
        end
        @testset "lifetime" begin
            # the Arrow.Table keeps the Python buffers alive
            y = pyconvert(Arrow.Table, pa.table(pydict(x = pa.array(pylist(1:10_000)))))
            GC.gc()
            pyimport("gc").collect()
            @test sum(y.x) == sum(1:10_000)
            # the pyarrow.Table keeps the Julia buffers alive
            y = pytable((x = collect(1:10_000),), :pyarrow)
            GC.gc()
            @test pyeq(
                Bool,
                pyimport("pyarrow.compute").sum(y.column("x")).as_py(),
                sum(1:10_000),
            )
        end
        @testset "roundtrip" begin
            x = (x = collect(1:100), y = string.(1:100))
            y = pyconvert(Arrow.Table, pytable(x, :pyarrow))
            @test collect(y.x) == x.x
            @test collect(y.y) == x.y
        end
    end
end
