# The corpus: whole programs, each a training or inference step written as
# plain Julia the way a user writes it, run against its challengers by one
# command, and recorded.
#
#     julia --project=test test/corpus/run.jl PROGRAM [--shape small|full] [--scenarios cold,warm,...] [--runs 2]
#         [--after PROGRAM[:SHAPE]] [--challengers]
#
# PROGRAM names a file here defining `instance(shape)`: the step as a
# function, its inputs in Float32, which results replace which inputs, and
# the target; its challengers are in challengers/challengers.jl. Or it is the
# path of a `.jl` file elsewhere that defines the same, a program whose code
# is not the repository's, recorded under the file's name without challengers;
# what its file loads is its own, and its environment the caller's (a
# JULIA_LOAD_PATH stacking what it needs). An instance may also say how it is
# prepared, keywords to `prepare` (`prepare = (; point = true)` for a program
# prepared on the caller's arrays as `compile` prepares), and that it has no
# Float64 reference (`check = false`). Its arrays on the device stay where they
# are.
#
# Tempest's side is a set of scenarios, each a way a program comes to its
# first result, all of them by default or those `--scenarios` names (none
# where it names none, for the challengers alone), and the
# set is run `--runs` times (2), each round in processes and stores of its
# own, so that each scenario's numbers come from as many processes. A
# process's stores are a directory of its own: TEMPEST_CACHE, whose `tuning`
# holds the record of times measured, the rates fitted and the decisions
# kept, and JULIA_OBJCACHE_PATH in it, the object cache of compiled kernels.
#
#   cold              A new process whose stores are empty: no kernel
#                     compiled, no time recorded and no decision kept. It
#                     prepares measuring close calls (TEMPEST_MEASURE=close,
#                     which preparing does only when asked) and settling what
#                     it measured, on the rates Tempest ships for the device
#                     where it ships them.
#   cold-unmeasured   The same with nothing timed (TEMPEST_MEASURE=none).
#   cold-known        A new process holding the tuning directory the round's
#                     cold process left, its record and its decisions, with an
#                     empty object cache: it replays the decisions and builds
#                     only its plan's kernels.
#   warm              A new process on everything the round's cold process
#                     left.
#   again             The program prepared a second time in the warm process,
#                     the same instance.
#   after             A new process with empty stores that prepares another
#                     program (`--after`: heat at its small shape, or node
#                     before heat), then this one with TEMPEST_CACHE moved to a
#                     new directory, so that no time is recorded and no
#                     decision kept for it. What it shares with the other is
#                     what a session shares and a store's path does not name:
#                     Julia's compiled code, the session's tables
#                     (`forget_session!`'s: kernels resolved by their content,
#                     packages' identities) and the object cache, which a
#                     process opens once before Julia 1.14, so that a kernel
#                     of the other's with the same content loads.
#   after-unmeasured  The same with nothing timed in either.
#
# Each preparation traces the step, prepares it, verifying every plan it
# forms, and executes it once: the seconds from the trace to that first
# result, the packages loaded and the instance made before. Of those seconds,
# Julia's compilation as its cumulative counter reads it, which sums the
# threads that compile and so may pass the seconds themselves. With them, the
# kernels compiled and those loaded from the object cache in the preparation,
# beside the plan's; the bytes the plan stores; the deciders, a recurrence's
# step's among them, that replayed their decisions and those the cover
# reached; and a hash of the plan, of what `explain` says of it and what runs
# each kernel, alike where two preparations reached one plan. Then it takes
# the step's outputs from the inputs as given and compares them with the step
# run eagerly in Float64 on the same inputs, widened, computed once a run of
# this command and kept for its processes: the agreement is the largest
# discrepancy of any output, its error in units of what the step run eagerly
# on the inputs as given loses (test/fixtures/agreement.jl), the note saying
# which output and the first output's. Last it times the step as replays of a
# captured graph of a few milliseconds of steps, the minimum over samples
# (measure.jl). With `--challengers`, each challenger then runs by its own
# script, through its launcher in challengers/.
#
# One row per scenario of each round, and per challenger's run, is appended
# to corpus.tsv in Tempest's scratch space `corpus`
# (~/.julia/scratchspaces/<Tempest's uuid>/corpus), or in the directory
# TEMPEST_CORPUS names, beside each job's log in logs/; the rows of one
# invocation share its `pass`, and each names the machine it ran on. A record
# begins with its columns' names, and holds them again wherever the columns
# change, so that rows of an earlier layout stay readable. Read it with
#
#     julia --project=test test/corpus/summarize.jl
#
# Every job runs under `flock` of TEMPEST_GPU_LOCK when it is set, as every
# job on a shared GPU must, and is stopped after TEMPEST_CORPUS_TIMEOUT
# seconds (1800). The SM clock recorded is the median of the clocks seen
# while the GPU was busy (challengers/clocked.sh), in the row's own process.
# TEMPEST_CORPUS_CHECK=0 skips the Float64 reference: its gradient is the
# interpreter's on the CPU, which holds every value it computes, and a
# program whose reference is past the host's memory is checked by a smaller
# instance its `check` names. TEMPEST_CORPUS_PROFILE names a file for every
# kernel of the step timed alone, with what runs it, its bytes and flops and
# the cover's estimate, and TEMPEST_CORPUS_EXPLAIN one for the plan; the warm
# process writes them last. A job killed by a signal stops the run: on this
# machine that is the memory the GPU shares running out. runtests.jl skips
# this directory.
#
# The preparation session (session/README.md) adds three scenarios, run apart
# from the others, each a process that runs the program as its user would:
# `compile` with every default but the case's target, two calls, and the
# second's outputs checked against the same function untraced, computed
# before in a process of its own and kept in TEMPEST_CORPUS_REFERENCES. Its
# processes run in session/'s environment, and their stores are one
# directory the three share, in TEMPEST_CORPUS_STORES; nothing is measured
# and no setting of Tempest's is given but where the stores are.
#
#   first             A new process whose stores are empty.
#   kept              A new process on the stores the first left.
#   doubled           A new process on the stores the two left, the program
#                     at its doubled shape (`instance(:doubled)`), twice its
#                     tokens or its batch.
#
#   second            The program after others: a process that prepares the
#                     corpus's gpt, lstm, heat and node at their small shapes,
#                     but the program itself where it is one of them, then
#                     the program, each called and the program checked, on
#                     stores of the scenario's own that a process preparing
#                     the same before it left.
#
# Each is clocked from outside: `seconds` runs from the moment the process
# is started (session/outside.sh) to the end of its check, and of them
# `checkpoint_s` read a checkpoint from disk; `compile_s` is `compile`'s,
# `calls_s` the two calls', `phases` the compiler's work by phase as
# `Compiler.tallied` tallies it. Each process writes what Julia compiles as it
# compiles it (`--trace-compile`), in `traces/` beside the logs: `compiled`
# counts the signatures compiled from the moment `compile` was called to the
# second call's end that name none of the program's code, and
# `compiled_process` those of the whole process (session/compiled.jl).

const HERE = @__DIR__
const PROJECT = dirname(HERE)
const COLUMNS = ("when", "pass", "host", "program", "shape", "scenario", "side", "commit", "device", "sm_mhz", "precision",
    "first_s", "julia_s", "step_ms", "kernels", "built", "loaded", "stored_bytes", "replayed", "covered", "plan", "agreement", "note",
    "seconds", "checkpoint_s", "compile_s", "calls_s", "phases", "compiled", "compiled_process", "trace", "window")
const SESSION = ("first", "kept", "doubled", "second")

# The programs the session's `second` scenario prepares before its program.
const BEFORE = ("gpt", "lstm", "heat", "node")
const SCENARIOS = ("cold", "cold-unmeasured", "cold-known", "warm", "again", "after", "after-unmeasured", SESSION...)

include(joinpath(HERE, "challengers", "challengers.jl"))
include(joinpath(HERE, "session", "compiled.jl"))

option(args, name, default) = (i = findfirst(==(name), args); i === nothing ? default : args[i + 1])

# Tempest's scratch space `corpus`, as test/fuzz's `fuzz`: Scratch is
# Tempest's dependency rather than the tests', so it is loaded by its identity.
function scratch_corpus()
    scratch = Base.require(Base.PkgId(Base.UUID("6c6a2e73-6563-6170-7368-637461726353"), "Scratch"))
    Base.invokelatest(scratch.get_scratch!, Base.UUID("aba8ef0c-1387-4c24-84ad-a51c8dc32f50"), "corpus")
end

record_directory() = haskey(ENV, "TEMPEST_CORPUS") ? abspath(ENV["TEMPEST_CORPUS"]) : scratch_corpus()

commit() = readchomp(`git -C $PROJECT describe --always --dirty --abbrev=7`)

device_name() = first(readlines(`nvidia-smi --query-gpu=name --format=csv,noheader`))

"""
Runs `cmd` as a GPU job in `env`: under the lock, the clock sampled, stopped
after the timeout, its output in `log`. Returns the exit code and the median
busy clock. A session's job (`clocked = false`) is not sampled, which takes
a processor, but told when it was started (session/outside.sh).
"""
function gpu_job(cmd, log; env = (), clocked = true)
    seconds = get(ENV, "TEMPEST_CORPUS_TIMEOUT", "1800")
    wrapper = clocked ? joinpath(HERE, "challengers", "clocked.sh") : joinpath(HERE, "session", "outside.sh")
    job = `bash $wrapper $seconds $cmd`
    lock = get(ENV, "TEMPEST_GPU_LOCK", nothing)
    lock === nothing || (job = `flock $lock $job`)
    process = open(io -> run(pipeline(ignorestatus(addenv(job, env...)); stdout = io, stderr = io)), log, "w")
    # A job the kernel killed for memory leaves the GPU's memory to the
    # machine again; another job now would meet the same end.
    process.termsignal != 0 && error("$cmd was killed by signal $(process.termsignal); see $log")
    status = process.exitcode
    status in (137, 139) && error("$cmd was killed (exit $status); see $log")
    line = last_line(l -> startswith(l, "corpus clock "), log)
    clock = line === nothing ? nothing : tryparse(Int, last(split(line)))
    (status, clock)
end

# The last line of a log that `f` accepts.
last_line(f, log) = (lines = readlines(log); i = findlast(f, lines); i === nothing ? nothing : lines[i])

# Why a job failed, in a line: the first error it printed, or how it ended.
function failure(log, status)
    status == 124 && return "timed out after $(get(ENV, "TEMPEST_CORPUS_TIMEOUT", "1800")) s"
    lines = readlines(log)
    i = findfirst(l -> occursin(r"ERROR|Error|error:", l), lines)
    i === nothing ? "exit $status" : first(strip(lines[i]), 200)
end

function row!(io, values)
    fields = map(c -> replace(string(something(get(values, Symbol(c), ""), "")), r"[\t\n]" => " "), COLUMNS)
    println(io, join(fields, '\t'))
    flush(io)
end

# A record's columns are named by its first line and again wherever they
# change: a line beginning with the first column's name.
is_header(line) = startswith(line, first(COLUMNS) * '\t')

function open_record(directory)
    path = joinpath(directory, "corpus.tsv")
    last_header = isfile(path) ? last_line(is_header, path) : nothing
    io = open(path, "a")
    last_header == join(COLUMNS, '\t') || println(io, join(COLUMNS, '\t'))
    io
end

stamp() = string(round(Int, time()))

## Tempest's side: the scenarios, each prepared in a process of a round.

"""
A preparation a process makes: of a program at a shape, recorded under its
scenario unless that is empty, with TEMPEST_CACHE moved first to `tuning`
unless that is empty.
"""
struct Preparation
    program::String
    shape::String
    scenario::String
    tuning::String
end

"""
One of a round's processes: the preparations it makes in turn, the directory
of the stores it starts on, the stores whose tuning directory it is given
before it starts unless that is empty, and what it measures, the
environment's TEMPEST_MEASURE: `close` where its scenarios measure, which
preparing does only when asked, and `none` where they do not, so that a row
means one thing whatever the caller's environment says. A process of the
preparation session measures nothing and is given nothing of Tempest's but
where its stores are (`measure` empty).
"""
struct Session
    preparations::Vector{Preparation}
    stores::String
    tuning_of::String
    measure::String
end

Session(preparations, stores) = Session(preparations, stores, "", "")

scenarios(s::Session) = filter(!isempty, map(p -> p.scenario, s.preparations))

# The settings that point a process at its stores (test/fixtures/stores.jl),
# and what it measures.
# A process of the preparation session is given where its stores are and
# nothing else of Tempest's, the device's cache of compiled code among them.
function session_env(s::Session)
    stores = ["TEMPEST_CACHE" => s.stores, "JULIA_OBJCACHE_PATH" => joinpath(s.stores, "objcache")]
    in_session(s) ? [stores; "CUDA_CACHE_PATH" => joinpath(s.stores, "nv")] : [stores; "TEMPEST_MEASURE" => s.measure]
end

in_session(s::Session) = isempty(s.measure)

# The processes of a round for the scenarios wanted, in the order they run:
# cold-known starts on the tuning directory the cold process left, before the
# warm one adds to it, and the warm one on all of it.
function sessions(program, shape, wanted, other, round)
    if any(in(SESSION), wanted)
        issubset(wanted, SESSION) || error("the session's scenarios run apart from the others")
        stores = joinpath(round, "stores")
        alone = [Session([Preparation(program, s == "doubled" ? "doubled" : shape, s, "")], stores) for s in ("first", "kept", "doubled") if s in wanted]
        "second" in wanted || return alone
        before = [Preparation(p, "small", "", "") for p in BEFORE if p != program_name(program)]
        after = joinpath(round, "second")
        return [alone; Session([before; Preparation(program, shape, "", "")], after); Session([before; Preparation(program, shape, "second", "")], after)]
    end
    any(in(wanted), ("cold-known", "warm", "again")) && !("cold" in wanted) &&
        error("cold-known, warm and again start on what cold leaves: run them with it")
    at(scenario; tuning = "") = Preparation(program, shape, scenario, tuning)
    before = Preparation(other..., "", "")
    stores(name) = joinpath(round, name)
    warm = "again" in wanted ? [at("warm"), at("again")] : [at("warm")]
    all = [
        Session([at("cold")], stores("cold"), "", "close"),
        Session([at("cold-known")], stores("cold-known"), stores("cold"), "close"),
        Session(warm, stores("cold"), "", "close"),
        Session([at("cold-unmeasured")], stores("cold-unmeasured"), "", "none"),
        Session([before, at("after"; tuning = stores("after-own"))], stores("after"), "", "close"),
        Session([before, at("after-unmeasured"; tuning = stores("after-unmeasured-own"))], stores("after-unmeasured"), "", "none")]
    filter(s -> any(in(wanted), scenarios(s)), all)
end

# One process of a round: a row for each of its scenarios, with its result
# or why it failed.
function session(s::Session, run, reference, directory)
    program, shape = program_name(s.preparations[end].program), s.preparations[end].shape
    names = join(scenarios(s), " and ")
    label = isempty(names) ? "filling" : replace(names, " and " => "+")
    log = joinpath(directory, "logs", "$program-$shape-tempest-$label-$run-$(stamp()).log")
    mkpath(s.stores)
    if !isempty(s.tuning_of)
        given = joinpath(s.tuning_of, "tuning")
        isdir(given) || return map(scenario -> (; scenario, side = "tempest", note = "no tuning directory left to start on"), scenarios(s))
        cp(given, joinpath(s.stores, "tuning"))
    end
    check = get(ENV, "TEMPEST_CORPUS_CHECK", "1") != "0" || in_session(s) ? ["--check", reference] : String[]
    preparations = reduce(vcat, [[p.program, p.shape, dash(p.scenario), dash(p.tuning)] for p in s.preparations])
    project = in_session(s) ? joinpath(HERE, "session") : PROJECT
    trace = joinpath("traces", replace(basename(log), r"\.log$" => ".trace"))
    traced = in_session(s) ? ["--trace-compile=$(joinpath(directory, trace))", "--trace-compile-timing"] : String[]
    in_session(s) && mkpath(joinpath(directory, "traces"))
    worker = in_session(s) ? ["--worker", "--session"] : ["--worker"]
    cmd = `$(Base.julia_cmd()) --startup-file=no $traced --project=$project $(joinpath(HERE, "run.jl")) $worker $check $preparations`
    println("tempest $program $shape, $(isempty(names) ? "filling the stores" : names), run $run: ", log)
    status, clock = gpu_job(cmd, log; env = session_env(s), clocked = !in_session(s))
    results = Dict{String, Any}()
    for line in filter(l -> startswith(l, "corpus result "), readlines(log))
        r = eval(Meta.parse(line[(length("corpus result ") + 1):end]))
        results[r.scenario] = in_session(s) ? merge(r, compiled_counts(joinpath(directory, trace), r.window), (; trace)) : r
    end
    map(scenarios(s)) do scenario
        r = get(results, scenario, nothing)
        r === nothing && return (; scenario, side = "tempest", sm_mhz = clock, note = failure(log, status))
        merge(r, (; side = "tempest", sm_mhz = clock))
    end
end

# What a run of the session compiled that names none of its program's code:
# in its window and in its whole process.
compiled_counts(trace, window) = isfile(trace * ".modules") ?
    (; compiled = length(counted(trace, window)), compiled_process = length(counted(trace))) : (;)

# An empty argument to the worker, and back.
dash(x) = isempty(x) ? "-" : x
undash(x) = x == "-" ? "" : x

# Tempest's rows, each given to `record` as its process ends: each round's
# processes in turn, in stores of the round's own, and the Float64 reference
# kept for all of them in one directory.
function tempest(record, program, shape, wanted, other, runs, directory)
    in_session = any(in(SESSION), wanted)
    reference = in_session ? references!(program, unique([shape, "doubled"]), directory) : mktempdir()
    for run in 1:runs
        round = in_session ? mktempdir(mkpath(get(ENV, "TEMPEST_CORPUS_STORES", tempdir()))) : mktempdir()
        for s in sessions(program, shape, wanted, other, round), r in session(s, run, reference, directory)
            r.scenario in wanted && record(r)
        end
        rm(round; recursive = true)
    end
    in_session || rm(reference; recursive = true)
end

# The session's references: each shape's outputs of the program untraced,
# computed where they are not kept already, in a process of their own before
# the session's, and kept in TEMPEST_CORPUS_REFERENCES, in the directory of
# the program's reference key (session/call.jl's `reference_key`). The key
# needs the program's `reads`, which only the session's environment loads,
# so the process computes it, and writes the directory to the file it is
# given (`.where` beside its log), which the runs then read.
function references!(program, shapes, directory)
    kept = mkpath(get(ENV, "TEMPEST_CORPUS_REFERENCES", joinpath(directory, "references")))
    log = joinpath(directory, "logs", "$(program_name(program))-references-$(stamp()).log")
    where = replace(log, r"\.log$" => ".where")
    println("references of $(program_name(program)) at $(join(shapes, ", ")): ", log)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(HERE, "session")) $(joinpath(HERE, "run.jl")) --reference $kept $where $program $shapes`
    status = open(io -> run(pipeline(ignorestatus(cmd); stdout = io, stderr = io)), log, "w").exitcode
    status == 0 || error("the references of $program failed (exit $status); see $log")
    isfile(where) || error("the references of $program name no directory; see $log")
    read(where, String)
end

function challengers(program, shape, directory)
    rows = []
    for c in challengers_of(program)
        log = joinpath(directory, "logs", "$program-$shape-$(c.name)-$(stamp()).log")
        println("challenger ", c.name, " for $program $shape: ", log)
        command = c.command(shape)
        if command isa String
            push!(rows, (; side = c.name, note = "unavailable: " * command))
            continue
        end
        status, clock = gpu_job(command, log)
        found = status == 0 ? c.parse(readlines(log)) : []
        isempty(found) && (push!(rows, (; side = c.name, sm_mhz = clock, note = "unavailable: " * failure(log, status))); continue)
        append!(rows, map(r -> merge(r, (; sm_mhz = clock)), found))
    end
    rows
end

## The worker: preparations and their measurements, in a process of its own.

# The worker's arguments: `--session` for a process of the preparation
# session, `--check` and the directory its references are kept in, then each
# preparation as its program, shape, scenario and tuning directory, `-` for
# one empty, in the order it makes them. A program's file is included once a
# process, and its instance at a shape made once.
function worker(args)
    in_session = "--session" in args
    args = filter(!=("--session"), args)
    i = findfirst(==("--check"), args)
    reference = i === nothing ? nothing : args[i + 1]
    rest = i === nothing ? args : args[[1:(i - 1); (i + 2):end]]
    in_session && return session_worker(rest, reference)
    @eval Main begin
        import cuBLAS, cuTile
        using Tempest, CUDACore
    end
    modules, cases = Dict{String, Module}(), Dict{Tuple{String, String}, Any}()
    for (program, shape, scenario, tuning) in Iterators.partition(rest, 4)
        scenario, tuning = undash(scenario), undash(tuning)
        m = get!(modules, program) do
            m = Core.eval(Main, :(module $(Symbol(program_name(program))) end))
            Base.include(m, program_file(program))
            Base.include(m, joinpath(HERE, "measure.jl"))
            m
        end
        case = get!(() -> Base.invokelatest(m.instance, Symbol(shape)), cases, (program, shape))
        isempty(tuning) || (ENV["TEMPEST_CACHE"] = mkpath(tuning))
        kept = reference === nothing || isempty(scenario) ? nothing : joinpath(reference, "$(program_name(program))-$shape.jls")
        result = Base.invokelatest(() -> m.measure(case; reference = kept, report = scenario == "warm"))
        println("corpus result ", repr(merge((; scenario), result)))
    end
end

# A process of the session: the kernel packages loaded as a user loads them,
# then each of its preparations by `called` (session/call.jl), checked where
# it is a scenario's. Beside the process's trace, how far it was written once
# the packages were loaded and the packages foreign to its programs
# (session/compiled.jl): those loaded but by a program, Tempest's extensions
# whoever loaded them.
function session_worker(args, reference)
    started = parse(Float64, ENV["TEMPEST_CORPUS_STARTED"])
    using_s = @elapsed @eval Main using Tempest, CUDACore, cuTile, cuBLAS, cuDNN
    loaded = traced()
    programs = Set{Base.PkgId}()
    for (program, shape, scenario, _) in Iterators.partition(args, 4)
        scenario = undash(scenario)
        before = Set(keys(Base.loaded_modules))
        m = session_module(program)
        instance_s = @elapsed case = Base.invokelatest(() -> m.instance(Symbol(shape)))
        union!(programs, setdiff(keys(Base.loaded_modules), before))
        kept = isempty(scenario) ? nothing : joinpath(reference, "$(program_name(program))-$shape.jls")
        result = Base.invokelatest(() -> m.called(case; reference = kept, started, using_s, instance_s))
        isempty(scenario) || println("corpus result ", repr(merge((; scenario), result)))
    end
    trace = Base.JLOptions().trace_compile
    trace == C_NULL && return
    toml = Base.require(Base.PkgId(Base.UUID("fa267f1f-6049-4f14-aa54-33bafae1ed76"), "TOML"))
    tempest = Base.invokelatest(() -> pkgdir(Main.Tempest))
    extensions = keys(get(Base.invokelatest(toml.parsefile, joinpath(tempest, "Project.toml")), "extensions", Dict()))
    foreign = [string(id.name) for id in keys(Base.loaded_modules) if !(id in programs) || id.name in extensions]
    open(unsafe_string(trace) * ".modules", "w") do io
        println(io, "loaded\t", loaded)
        foreach(name -> name == "Main" || println(io, "foreign\t", name), sort!(unique!(foreign)))
    end
end

function session_module(program)
    m = Core.eval(Main, :(module $(Symbol(program_name(program))) end))
    Base.include(m, program_file(program))
    Base.include(m, joinpath(HERE, "session", "call.jl"))
    m
end

# The references of a program at shapes: its outputs untraced on the host,
# its arrays widened and as given (`untraced_outputs`, session/call.jl),
# where they are not kept already in the directory of its reference key,
# which it writes to the file `where` last.
function reference_worker(args)
    kept, where, program, shapes = args[1], args[2], args[3], args[4:end]
    m = session_module(program)
    at = mkpath(joinpath(kept, "$(program_name(program))-$(Base.invokelatest(() -> m.reference_key(program_file(program))))"))
    for shape in shapes
        path = joinpath(at, "$(program_name(program))-$shape.jls")
        isfile(path) && continue
        seconds = @elapsed exact, lost = Base.invokelatest(() -> (m.untraced_outputs(Symbol(shape), true), m.untraced_outputs(Symbol(shape), false)))
        Base.invokelatest(() -> m.reference!(path, exact, lost))
        println("reference of $(program_name(program)) at $shape in ", round(seconds; digits = 1), " s")
    end
    write(where, at)
end

# A program is a corpus file's name or the path of a file elsewhere: its file,
# the name it is recorded and logged under, and its challengers.
by_path(program) = endswith(program, ".jl")
program_file(program) = by_path(program) ? program : joinpath(HERE, program * ".jl")
program_name(program) = splitext(basename(program))[1]
challengers_of(program) = by_path(program) ? [] : CHALLENGERS[program]

# A program as the command names it, its path made absolute.
function program_given(program)
    by_path(program) && return isfile(program) ? abspath(program) : error("no file $program")
    isfile(program_file(program)) && haskey(CHALLENGERS, program) || error("$program is no program of the corpus")
    program
end

# The program prepared before this one in the after scenarios, and its shape.
function before(program, args)
    given = option(args, "--after", program == "heat" ? "node" : "heat")
    other, shape = occursin(r":[^/]*$", given) ? rsplit(given, ':'; limit = 2) : (given, "small")
    other = program_given(String(other))
    program_name(other) == program_name(program) && error("--after names the program itself")
    (other, String(shape))
end

function main(args)
    if "--worker" in args
        return worker(args[(findfirst(==("--worker"), args) + 1):end])
    end
    if "--reference" in args
        return reference_worker(args[(findfirst(==("--reference"), args) + 1):end])
    end
    program = program_given(first(args))
    shape = option(args, "--shape", "small")
    wanted = filter(!isempty, split(option(args, "--scenarios", join(SCENARIOS, ',')), ','))
    foreach(s -> s in SCENARIOS || error("$s is no scenario; the scenarios are $(join(SCENARIOS, ", "))"), wanted)
    runs = parse(Int, option(args, "--runs", "2"))
    directory = record_directory()
    mkpath(joinpath(directory, "logs"))
    println("record: ", joinpath(directory, "corpus.tsv"))
    common = (; pass = stamp(), host = gethostname(), program = program_name(program), shape, commit = commit(), device = device_name())
    io = open_record(directory)
    tempest(program, shape, wanted, before(program, args), runs, directory) do r
        row!(io, merge(common, (; when = stamp()), r))
        println(r)
    end
    if "--challengers" in args
        for r in challengers(program, shape, directory)
            row!(io, merge(common, (; when = stamp()), r))
            println(r)
        end
    end
    close(io)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
