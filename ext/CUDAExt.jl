# The CUDA target: buffers are device arrays, and the generated floor runs one
# thread per item, or a block per part of an item it splits.
module CUDAExt

using Tempest
using CUDACore
import Tempest: CUDATarget

Tempest.Compiler.target_for(x::CuArray) = CUDATarget(; device = Tempest.Compiler.device_of(x))
Tempest.Compiler.device_of(@nospecialize(x::CuArray)) = CUDACore.deviceid(CUDACore.device(x))
# A view or reshape of a device's array is on its parent's device.
Tempest.Compiler.device_of(@nospecialize(x::CUDACore.AnyCuArray)) = Tempest.Compiler.device_of(parent(x))
# On another device, the task's state there is kept apart from its state on
# the device it was on, which CUDA.jl gives back, its stream too, as `f`
# ends. A task on the device already runs `f` as it is: switching costs a
# call of the driver, 0.2 μs on GB10, and a compiled call enters at its
# binding, its run and its results.
Base.@nospecializeinfer function Tempest.Compiler.on_device(@nospecialize(f), ::CUDATarget, device::Int)
    state = CUDACore.task_local_state()
    state !== nothing && CUDACore.deviceid(state.device) == device && return f()
    CUDACore.device!(Tempest.Compiler.Thunk(f), device)
end
Base.@nospecializeinfer Tempest.Compiler.allocate(::CUDATarget, @nospecialize(T), n) = CuArray{T}(undef, n)
# A copy of `x` on the device, filled rather than constructed from `x`:
# CuArray's constructor from an array dispatches among every package's
# constructor methods, so code that reached it, the cover entire, was compiled
# again in each session where cuBLAS added its own (a Diagonal's).
Base.@nospecializeinfer Tempest.Compiler.upload(::CUDATarget, @nospecialize(x)) = copyto!(CuArray{eltype(x)}(undef, size(x)), x)
Base.@nospecializeinfer Tempest.Compiler.bindable(::CUDATarget, @nospecialize(x)) = x isa CuArray
# An array on the host other than an `Array`, a stepped view of one say,
# which the device's copy cannot read or write in one piece, goes to or
# from a buffer through an `Array`.
Base.@nospecializeinfer Tempest.Compiler.upload!(::CUDATarget, @nospecialize(buffer), @nospecialize(x)) =
    x isa Union{Array, CUDACore.AnyCuArray} ? copyto!(buffer, x) : copyto!(buffer, Array(x))
Base.@nospecializeinfer Tempest.Compiler.download!(::CUDATarget, @nospecialize(x), @nospecialize(buffer)) =
    x isa Union{Array, CUDACore.AnyCuArray} ? copyto!(x, buffer) : copyto!(x, Array(buffer))

# cuTile compiles a kernel for the alignment of each address it was built on,
# up to 128 bytes, which every allocation has.
const ALIGNMENT = 128

Base.@nospecializeinfer Tempest.Compiler.pointable(::CUDATarget, @nospecialize(x), at) = x isa CuArray{<:Any, <:Any, CUDACore.DeviceMemory} && at % ALIGNMENT == 0

function Tempest.Compiler.task_state(::CUDATarget)
    CUDACore.task_local_state() === nothing && return () -> nothing
    context, stream = CUDACore.context(), CUDACore.stream()
    () -> (CUDACore.context!(context); CUDACore.stream!(stream))
end

## Devices.

# CUDA.jl learns which stream last used an array, and whether work on it is
# pending, from the operations it submits, which the floor's, cuTile's and
# cuBLAS's launches are not. An address a task takes outside those
# operations it counts as the task's use of the array, on its stream, from
# then on and until an operation on another stream takes the array: what
# another stream still has to run on the array is waited for as the address
# is taken, and whatever uses the array next on another stream waits for
# the task's stream as it is by then, the launches made since among its
# work. So each call takes its results' addresses before its launches.
# Taken as used on the task's stream by an operation, a result was the
# stream's only for the work launched till then: once a reader on another
# stream had waited for it, the next call's launches wrote it unseen, and
# it was read before it was written (on a second device, whose stream no
# reader shared).
Tempest.Compiler.taken(::CUDATarget, @nospecialize(x)) = (pointer(x); nothing)

# The bytes a crossing stages through the host at a time, and how many
# buffers it stages them through: one chunk's upload runs beside the next
# one's download, 7.7 GB/s between two RTX A6000s without peer access, where
# the whole value through one buffer ran at half that; 52 GB/s between two
# H100s, of the 55 each moves to or from the host alone.
const CHUNK = 8 << 20
const STAGES = 2

# The NUMA node a device is attached to, as Linux reports it for the device's
# PCI address, or `nothing` where there is no node to choose: one node online,
# none reported for the device (-1, as on GB10), or a system other than Linux.
function host_node(device::Int)
    online = "/sys/devices/system/node/online"
    Sys.islinux() && isfile(online) && occursin(r"[-,]", read(online, String)) || return nothing
    pci(a, pad) = string(CUDACore.attribute(CUDACore.CuDevice(device), a); base = 16, pad)
    address = join((pci(CUDACore.DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, 4), pci(CUDACore.DEVICE_ATTRIBUTE_PCI_BUS_ID, 2), pci(CUDACore.DEVICE_ATTRIBUTE_PCI_DEVICE_ID, 2)), ':')
    path = "/sys/bus/pci/devices/$address.0/numa_node"
    node = isfile(path) ? parse(Int, readchomp(path)) : -1
    node < 0 ? nothing : node
end

# set_mempolicy(2) and get_mempolicy(2), which the C library does not wrap,
# by their numbers on the architectures CUDA runs Linux on.
const MEMPOLICY = Sys.islinux() ? get((x86_64 = (238, 239), aarch64 = (237, 236)), Sys.ARCH, nothing) : nothing

# The memory policy of the calling thread, 0 where it has none of its own, or
# `nothing` where there is none to ask for: a system whose numbers are not
# known, or one that refuses the question, as a container does a process
# without the capability.
function thread_policy()
    MEMPOLICY === nothing && return nothing
    mode = Ref{Cint}(-1)
    asked = @ccall syscall(last(MEMPOLICY)::Clong; mode::Ptr{Cint}, C_NULL::Ptr{Culong}, 0::Culong, C_NULL::Ptr{Cvoid}, 0::Culong)::Clong
    asked == 0 ? Int(mode[]) : nothing
end

# `f()` with the pages the thread commits preferring `node`, the thread's
# policy the default again after: where there is a node, and the thread has
# no policy of its own (one given the process by `numactl`, say), which is
# left to decide, as is a system that tells of none (see `thread_policy`).
# `f` must not yield, as the policy is the thread's and a task may resume on
# another.
function near(f, node)
    (node === nothing || thread_policy() != 0) && return f()
    set = first(MEMPOLICY)
    mask = zeros(Culong, node ÷ 64 + 1)
    mask[end] = one(Culong) << (node % 64)
    (@ccall syscall(set::Clong; 1::Cint, mask::Ptr{Culong}, (64length(mask) + 1)::Culong)::Clong) == 0 || return f()
    try
        f()
    finally
        @ccall syscall(set::Clong; 0::Cint, C_NULL::Ptr{Culong}, 0::Culong)::Clong
    end
end

"""
The page-locked host memory a crossing copies through, a buffer per stage,
mapped in every context, and per buffer an event on each device: its
download recorded on the source's stream, its upload on the reader's. A
download into a buffer waits on the device for the buffer's last upload,
of this execution or the one before, and an upload for its download.
"""
mutable struct Staging
    const host::Vector{CUDACore.HostMemory}
    const downloaded::Vector{CUDACore.CuEvent}
    const uploaded::Vector{CUDACore.CuEvent}
end

# Staging for `bytes` from device `from` to the task's: as many chunks as the
# bytes fill, up to `STAGES`, committed by the driver as it allocates them on
# the source's node, not wherever the thread happened to be: an RTX A6000
# copies to and from the other node's memory 6–9% slower, the download the
# more (6.9 GB/s down, 7.1 up, 7.5 near). Devices on one node share it, and
# of two the source's keeps the download near. It is freed once the last copy
# through it is done.
function Staging(bytes, from::Int)
    n = min(STAGES, cld(bytes, CHUNK))
    host = near(host_node(from)) do
        [CUDACore.alloc(CUDACore.HostMemory, min(bytes, CHUNK), CUDACore.MEMHOSTALLOC_PORTABLE) for _ in 1:n]
    end
    downloaded = CUDACore.device!(() -> [CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING) for _ in 1:n], from)
    uploaded = [CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING) for _ in 1:n]
    CUDACore.resource_finalizer(Staging(host, downloaded, uploaded)) do s
        foreach(CUDACore.synchronize, s.uploaded)
        foreach(CUDACore.free, s.host)
    end
end

"""
The link two devices share, where each reaches the other's memory, as
NVLink joins them: a crossing over it is one copy by the driver from the
source to the reader, with no host between, 390 GB/s between two H100s over
eighteen links, where the staged copy ran at 52. The driver takes the link
only for memory the other device may map. CUDA.jl allocates from a pool of
each device's, which the driver shows to no other device until it is
granted, and copies between pools not granted by a path of its own, 37 GB/s
there, slower than through the host: so the source's pool is granted to the
reader's device, which covers what was allocated before the grant, and
serves copies either way. `copied` is recorded on the source's link out
after the copy, for the lane's stream on the reader to wait for (see
`Lane`).
"""
struct Direct
    copied::CUDACore.CuEvent
end

# The link from device `from` to the task's, its pool granted, or nothing
# where the two do not reach each other's memory or either allocates
# otherwise than from a pool.
function Direct(from::Int)
    source, reader = CUDACore.CuDevice(from), CUDACore.device()
    CUDACore.can_access_peer(reader, source) && CUDACore.stream_ordered(source) && CUDACore.stream_ordered(reader) || return nothing
    CUDACore.access!(CUDACore.pool_create(source), reader, CUDACore.ACCESS_FLAGS_PROT_READWRITE)
    Direct(CUDACore.device!(() -> CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING), from))
end

"""
A crossing on CUDA's target: buffer `from` on one device, from `offset`
bytes in, copied into `to` on another, as many bytes as `to` holds, by
`way`: over the link the two devices share where there is one (see
`Direct`), else through page-locked host memory (see `Staging`), the copy
that every pair of devices can make. Either way it leaves the source by its
link out and ends on the lane's stream on the reader (see `Lane`), so that
the copy runs beside both devices' kernels, and neither device waits for
the host nor the host for either. It reads and writes its buffers by
addresses taken where they were given it, each on its own device with the
task's own stream, never on a lane's: CUDA.jl learns from the operations it
submits which stream an array is used on, and would order the next use of
one after a lane's stream, or wait for it on the host. Its schedule orders
it after what wrote its source and before what reads its copy (see
`Tempest.Compiler.Schedule`). It runs as it is replayed between the graphs
of the devices around it rather than recorded (see `capture`), and repoints
as a `Copy` does.
"""
mutable struct Crossing{W}
    to::Any
    from::Any
    to_address::CUDACore.CuPtr{Cvoid}
    from_address::CUDACore.CuPtr{Cvoid}
    const from_device::Int
    const values::Pair{Int, Int}
    const offset::Int
    const way::W
end

# The address of buffer `x`, taken with the task on its device.
address(x) = CUDACore.device!(() -> reinterpret(CUDACore.CuPtr{Cvoid}, pointer(x)), Tempest.Compiler.device_of(x))

function Tempest.Compiler.crossing(::CUDATarget, to, from, values::Pair{Int, Int}, offset::Int)
    bytes = offset * sizeof(eltype(from))
    bytes + sizeof(to) <= sizeof(from) || throw(DimensionMismatch("a crossing copies $(sizeof(to)) bytes from $bytes bytes into a source of $(sizeof(from))"))
    source = Tempest.Compiler.device_of(from)
    direct = Direct(source)
    way = direct === nothing ? Staging(sizeof(to), source) : direct
    Crossing(to, from, address(to), address(from), source, values, bytes, way)
end

Tempest.Compiler.Implement.repoints(::Crossing) = true

function Tempest.Compiler.Implement.repoint!(c::Crossing, value, buffer)
    if first(c.values) == value
        c.to = buffer
        c.to_address = address(buffer)
    end
    if last(c.values) == value
        c.from = buffer
        c.from_address = address(buffer)
    end
    c
end

# Run on its lane (see `on_stream`): the task on the reader's device, and
# each device's stream the lane's there, the source's link out and the
# reader's stream.
(c::Crossing)() = cross!(c.way, c)

# One copy on the source's link out, which the reader's stream waits for.
function cross!(d::Direct, c::Crossing)
    reader = CUDACore.context()
    CUDACore.device!(c.from_device) do
        CUDACore.cuMemcpyPeerAsync(c.to_address, reader, c.from_address + c.offset, CUDACore.context(), sizeof(c.to), CUDACore.stream())
        CUDACore.record(d.copied)
    end
    CUDACore.wait(d.copied)
    nothing
end

# Chunk by chunk, each chunk's download on the source's link out and its
# upload on the reader's stream.
function cross!(s::Staging, c::Crossing)
    bytes = sizeof(c.to)
    for (i, at) in enumerate(0:CHUNK:(bytes - 1))
        k = mod1(i, length(s.host))
        n = min(CHUNK, bytes - at)
        host = pointer(s.host[k])
        CUDACore.device!(c.from_device) do
            CUDACore.wait(s.uploaded[k])
            CUDACore.cuMemcpyDtoHAsync_v2(host, c.from_address + c.offset + at, n, CUDACore.stream())
            CUDACore.record(s.downloaded[k])
        end
        CUDACore.wait(s.downloaded[k])
        CUDACore.cuMemcpyHtoDAsync_v2(c.to_address + at, host, n, CUDACore.stream())
        CUDACore.record(s.uploaded[k])
    end
    nothing
end

## Streams.

"""
A device's own stream: the task's stream on it, where CUDA.jl's operations
and Tempest's launches run, entered by entering the device.
"""
struct Own
    device::Int
end

"""
The lane of an ordered pair of devices, where the crossings from one to the
other run beside both devices' kernels, in order: the source's link out,
which every lane from the source leaves by (see `link`), and a stream on
the reader, where this lane's work ends, each a stream of its own that
CUDA.jl's operations never use. A staged crossing's downloads take the link
out and its uploads the reader's stream; a direct one's copy takes the link
out, and the reader's stream waits for it (see `Crossing`). A device copies
one chunk at a time in each direction, and of two streams with copies ready
keeps to one until it has none: a stream per lane on the source would have
the link drain one lane's backlog while another's reader waits, where one
stream, launched in the order the sources are written, takes each copy once
its source is. What arrives at a reader is a stream per lane. A crossing's
last work on the reader's stream waits for its last on the link out, so
that what is launched on the lane after a wait on the link out waits for it
too, and the lane's work ends on the reader's stream.
"""
struct Lane
    from::Int
    to::Int
    out::CUDACore.CuStream
    upload::CUDACore.CuStream
end

Tempest.Compiler.stream(::CUDATarget, device::Int) = Own(device)

# A device's link out: a stream of its own on it.
Tempest.Compiler.link(::CUDATarget, ::Int) = CUDACore.CuStream(; flags = CUDACore.STREAM_NON_BLOCKING)

function Tempest.Compiler.lane(target::CUDATarget, from::Int, to::Int, out::CUDACore.CuStream)
    upload = Tempest.Compiler.on_device(() -> CUDACore.CuStream(; flags = CUDACore.STREAM_NON_BLOCKING), target, to)
    Lane(from, to, out, upload)
end

Base.@nospecializeinfer Tempest.Compiler.on_stream(@nospecialize(f), target::CUDATarget, s::Own) = Tempest.Compiler.on_device(f, target, s.device)

"""
A task's stream as a use of an executable finds it (see
`Tempest.Compiler.task_stream`): the stream, and its generation, which
CUDA.jl counts up as it hands the stream of a task that has ended, idle by
then, to a new task.
"""
struct TaskStream
    stream::CUDACore.CuStream
    generation::Int
end

function Tempest.Compiler.task_stream(::CUDATarget)
    stream = CUDACore.stream()
    TaskStream(stream, CUDACore.generation(stream))
end

# A stream destroyed with its context has no work left, and one handed to
# another task since had none as it was handed over (see `TaskStream`):
# neither is waited for.
function Tempest.Compiler.quiesce(::CUDATarget, s::TaskStream)
    CUDACore.isvalid(s.stream) && CUDACore.generation(s.stream) == s.generation || return nothing
    after_captures(() -> CUDACore.synchronize(s.stream))
    nothing
end

# The task on the reader's device, and on each device the lane's stream the
# task's, as a crossing's run takes them (see `Crossing`).
Base.@nospecializeinfer function Tempest.Compiler.on_stream(@nospecialize(f), target::CUDATarget, l::Lane)
    Tempest.Compiler.on_device(target, l.from) do
        CUDACore.stream!(Tempest.Compiler.Thunk(() -> Tempest.Compiler.on_device(() -> CUDACore.stream!(Tempest.Compiler.Thunk(f), l.upload), target, l.to)), l.out)
    end
end

Tempest.Compiler.event(::CUDATarget, stream) = CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING)

# Live, outside a capture: a recording takes a step's waits and record as
# nodes of its own (see `steps_recorded`).
Tempest.Compiler.record!(::CUDATarget, ::Own, e) = CUDACore.cuEventRecord(e, CUDACore.stream())
Tempest.Compiler.record!(::CUDATarget, l::Lane, e) = CUDACore.cuEventRecord(e, l.upload)
Tempest.Compiler.wait!(::CUDATarget, ::Own, e) = CUDACore.cuStreamWaitEvent(CUDACore.stream(), e, 0)
Tempest.Compiler.wait!(target::CUDATarget, l::Lane, e) = Tempest.Compiler.on_device(() -> CUDACore.cuStreamWaitEvent(l.out, e, 0), target, l.from)

const THREADS = 256

Tempest.Compiler.default_device(::CUDATarget) = CUDACore.deviceid(CUDACore.device())
Tempest.Compiler.device_name(target::CUDATarget) = Tempest.Compiler.device_name(target, Tempest.Compiler.home_device(target))
Tempest.Compiler.device_name(::CUDATarget, device::Int) = CUDACore.name(CUDACore.CuDevice(device))

# The compilers' package holds tileiras and ptxas, which assemble the tile and
# floor kernels; the driver loads them.
Tempest.Compiler.toolchain(::CUDATarget) =
    ["CUDA compiler" => string(pkgversion(CUDACore.CUDA_Compiler_jll)), "CUDA driver" => string(CUDACore.driver_version())]

Tempest.Compiler.measurable(::CUDATarget) = true

# Every stream's work done, so that a claim is timed after what was launched
# before it.
Tempest.Compiler.quiesce(target::CUDATarget) = after_captures(() -> Tempest.Compiler.on_device(CUDACore.device_synchronize, target))

# `wait()`, which waits for a device or a stream, once no capture keeps it
# from waiting: CUDA.jl refuses to wait for the device while any task
# captures a graph, and for a stream while its task does, before it waits,
# and the wait is made again once the capture has ended.
function after_captures(wait)
    while true
        try
            return wait()
        catch err
            err isa CUDACore.CaptureError || rethrow()
            sleep(0.001)
        end
    end
end

# A captured graph. The driver crashes destroying a graph whose kernels'
# modules were unloaded first, and objects that die in one collection are
# finalized in no order we choose: so what a graph launches stays alive in
# `GRAPHS` until the graph's own finalizer has destroyed it, and graphs alive
# at exit are destroyed before finalizers run.
#
# A graph keeps, per step it recorded, its nodes as the executable graph has
# them now (`Node`), so that a step whose launches were pointed elsewhere is
# changed in place (`retarget!`): the words of its kernels' arguments that
# hold a moved value's address are rewritten, and the executable graph takes
# the kernels' new arguments, 0.3 μs a kernel on GB10 where recording the
# graph again took 3.7. Which words hold an address is learned, not assumed,
# as a library's kernels say nothing of their arguments: the step is
# recorded alone with its launches pointed elsewhere, and the words that
# changed, each by exactly what its value moved, are the ones to rewrite.
# A library may choose its kernels by an address's alignment, so a move to
# an address aligned otherwise than those seen is learned again. A step whose
# kernels' arguments changed otherwise, as cuBLAS's hold bytes of the host
# stack it built them on, or an address packed with other fields (a tensor
# map's), is recorded alone at each move, and the executable graph takes its
# kernels' arguments from that record; a step whose kernels or other nodes
# changed, as a library choosing another kernel, is recorded again with the
# rest.
mutable struct Graph
    exec::CUDACore.CuGraphExec
    # The graph the executable was made from, whose nodes name its own.
    graph::CUDACore.CuGraph
    steps::Vector{Tempest.Compiler.Scheduled}
    nodes::Vector{Vector{Any}}
    # Per step, the node recording its signal (a `Node`), or `nothing` where
    # it signals nothing (see `steps_recorded`).
    signals::Vector{Any}
    # Per step and value, where its address is in the step's kernels, and
    # the alignments it was learned at.
    slots::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int, Int, Int}}}
    aligned::Dict{Tuple{Int, Int}, Set{Int}}
    # The steps recorded alone at each move.
    recorded::Set{Int}
end

const GRAPHS = WeakKeyDict{Graph, Any}()

# A kernel node as the executable graph launches it: its launch, and its
# arguments' bytes, each argument's own (`cuFuncGetParamInfo`).
struct Kernel
    node::CUDACore.CUgraphNode
    params::CUDACore.CUDA_KERNEL_NODE_PARAMS
    arguments::Vector{Vector{UInt8}}
    pointers::Vector{Ptr{Cvoid}}
end

# Another node: its kind and parameters, which a step must keep to be
# changed in place, as the executable graph has them now; a kind whose
# parameters are not read keeps `nothing`, and a step with one is recorded
# again. A copy's addresses are among its parameters, changed where they are.
mutable struct Node
    const node::CUDACore.CUgraphNode
    const kind::CUDACore.CUgraphNodeType
    params::Any
end

function node_record(node)
    kind = Ref{CUDACore.CUgraphNodeType}()
    CUDACore.cuGraphNodeGetType(node, kind)
    if kind[] == CUDACore.CU_GRAPH_NODE_TYPE_KERNEL
        p = Ref{CUDACore.CUDA_KERNEL_NODE_PARAMS}()
        CUDACore.cuGraphKernelNodeGetParams_v2(node, p)
        p[].kernelParams == C_NULL && return Node(node, kind[], nothing)
        func = p[].func
        if func == C_NULL
            f = Ref{CUDACore.CUfunction}()
            CUDACore.cuKernelGetFunction(f, p[].kern)
            func = f[]
        end
        arguments = Vector{UInt8}[]
        offset, size = Ref{Csize_t}(), Ref{Csize_t}()
        while CUDACore.unchecked_cuFuncGetParamInfo(func, length(arguments), offset, size) == CUDACore.CUDA_SUCCESS
            argument = unsafe_load(p[].kernelParams, length(arguments) + 1)
            push!(arguments, copy(unsafe_wrap(Array, Ptr{UInt8}(argument), Int(size[]))))
        end
        return Kernel(node, p[], arguments, Ptr{Cvoid}[pointer(a) for a in arguments])
    elseif kind[] == CUDACore.CU_GRAPH_NODE_TYPE_MEMSET
        p = Ref{CUDACore.CUDA_MEMSET_NODE_PARAMS}()
        CUDACore.cuGraphMemsetNodeGetParams(node, p)
        return Node(node, kind[], p[])
    elseif kind[] == CUDACore.CU_GRAPH_NODE_TYPE_MEMCPY
        p = Ref{CUDACore.CUDA_MEMCPY3D}()
        CUDACore.cuGraphMemcpyNodeGetParams(node, p)
        return Node(node, kind[], p[])
    elseif kind[] == CUDACore.CU_GRAPH_NODE_TYPE_EVENT_RECORD
        e = Ref{CUDACore.CUevent}()
        CUDACore.cuGraphEventRecordNodeGetEvent(node, e)
        return Node(node, kind[], e[])
    end
    Node(node, kind[], nothing)
end

# A node's dependencies, read with their edges' data: the driver refuses to
# leave it out where an edge has any, as a library's programmatic launch's.
function dependencies(node)
    n = Ref{Csize_t}(0)
    CUDACore.cuGraphNodeGetDependencies_v2(node, C_NULL, C_NULL, n)
    out = Vector{CUDACore.CUgraphNode}(undef, n[])
    edges = Vector{CUDACore.CUgraphEdgeData}(undef, n[])
    n[] > 0 && CUDACore.cuGraphNodeGetDependencies_v2(node, out, edges, n)
    out
end

# The steps captured as one graph, and per step its nodes: those the frontier
# after the step depends on, back to the step before's. Each step is captured
# by itself, after the step before, with the task on the steps' stream (see
# `capture`): a library records a call within a longer capture otherwise than
# alone (cuBLAS, a word of its kernels' arguments), and `retarget!` learns
# from a step captured alone. A step's waits, before it, and its record,
# after it, are captures of their own, whose nodes hold no address and are
# no step's: the driver takes a wait or a record in a capture only as an
# external one, a node waiting for the record launched last before the graph
# or recording at each launch, and refuses those flags outside a capture.
# Per step, the node recording its signal is kept, as the graph has it.
function steps_recorded(target, steps)
    graph = CUDACore.CuGraph()
    after = CUDACore.CuGraphNode[]
    # Each capture's frontier, and whether its nodes are a step's.
    marks = Tuple{Bool, Vector{CUDACore.CUgraphNode}}[]
    function mark!(f, step::Bool)
        after = captured!(f, graph; after)
        push!(marks, (step, CUDACore.CUgraphNode[n.handle for n in after]))
    end
    signals = Any[]
    for s in steps
        isempty(s.waits) || mark!(() -> foreach(e -> CUDACore.cuStreamWaitEvent(CUDACore.stream(), e, CUDACore.CU_EVENT_WAIT_EXTERNAL), s.waits), false)
        mark!(() -> s.step.run(), true)
        s.signal === nothing || mark!(() -> CUDACore.cuEventRecordWithFlags(s.signal, CUDACore.stream(), CUDACore.CU_EVENT_RECORD_EXTERNAL), false)
        push!(signals, s.signal === nothing ? nothing : node_record(only(last(marks)[2])))
    end
    seen = Set{CUDACore.CUgraphNode}()
    nodes = Vector{Any}[]
    for (step, mark) in marks
        mine, todo = CUDACore.CUgraphNode[], copy(mark)
        while !isempty(todo)
            n = pop!(todo)
            n in seen && continue
            push!(seen, n)
            push!(mine, n)
            append!(todo, dependencies(n))
        end
        step && push!(nodes, Any[node_record(n) for n in reverse!(mine)])
    end
    graph, nodes, signals
end

# `f` captured into `graph`, after `after`. A capture that starts while CUDA.jl
# waits for the GPU to release memory, as it does when an allocation of another
# task (a group built at the same time, a kernel's measurement) reclaims, fails
# before it captures anything, and is tried again once the release is done.
function captured!(f, graph; after)
    while true
        try
            return CUDACore.capture!(f, graph; after)
        catch err
            err isa ErrorException && startswith(err.msg, "Cannot start a graph capture while CUDA.jl is waiting") || rethrow()
            sleep(0.001)
        end
    end
end

# A run of crossings is not recorded: it runs as it is replayed (see
# `Crossing`), as the steps of a target without graphs do, and is changed by
# repointing its copies alone.
function Tempest.Compiler.capture(target::CUDATarget, steps, keep)
    Tempest.Compiler.crosses(first(steps).step) && return steps
    graph, nodes, signals = steps_recorded(target, steps)
    exec = CUDACore.instantiate(graph)
    g = finalizer(g -> (finalize(g.exec); finalize(g.graph)), Graph(exec, graph, steps, nodes, signals, Dict(), Dict(), Set{Int}()))
    GRAPHS[g] = keep
    g
end

# Updated in place where the graph recorded again launches the same kernels,
# as it does when only addresses moved; the records take its launches.
function Tempest.Compiler.recapture(target::CUDATarget, g::Graph, steps, keep)
    graph, nodes = steps_recorded(target, steps)
    if alike(g.nodes, nodes) && CUDACore.update(g.exec, graph; throw_error = false)
        foreach((old, new) -> foreach(adopt!, old, new), g.nodes, nodes)
        finalize(graph)
        g.steps = steps
        return g
    end
    finalize(graph)
    Tempest.Compiler.release(target, g)
    Tempest.Compiler.capture(target, steps, keep)
end

alike(a::Vector{Vector{Any}}, b::Vector{Vector{Any}}) = length(a) == length(b) && all(((x, y),) -> length(x) == length(y) && all(splat(alike), zip(x, y)), zip(a, b))
alike(a::Kernel, b::Kernel) = a.params.func == b.params.func && a.params.kern == b.params.kern &&
    (a.params.gridDimX, a.params.gridDimY, a.params.gridDimZ) == (b.params.gridDimX, b.params.gridDimY, b.params.gridDimZ) &&
    (a.params.blockDimX, a.params.blockDimY, a.params.blockDimZ, a.params.sharedMemBytes) ==
        (b.params.blockDimX, b.params.blockDimY, b.params.blockDimZ, b.params.sharedMemBytes) &&
    length.(a.arguments) == length.(b.arguments)
alike(a::Node, b::Node) = a.kind == b.kind
alike(a, b) = false

# The record of a node takes the arguments of its counterpart in a graph
# recorded again, whose launch it now is.
adopt!(a::Kernel, b::Kernel) = foreach(copyto!, a.arguments, b.arguments)
adopt!(a::Node, b::Node) = (a.params = b.params; nothing)

# Launch the kernel node as its record has it now.
function relaunch!(g::Graph, k::Kernel)
    p = k.params
    params = Ref(CUDACore.CUDA_KERNEL_NODE_PARAMS(p.func, p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX, p.blockDimY, p.blockDimZ,
        p.sharedMemBytes, pointer(k.pointers), C_NULL, p.kern, p.ctx))
    GC.@preserve k CUDACore.cuGraphExecKernelNodeSetParams_v2(g.exec, k.node, params)
end

# The alignment of an address, in powers of two up to 4096 bytes.
alignment(address) = min(trailing_zeros(address), 12)

Base.@nospecializeinfer function Tempest.Compiler.retarget!(target::CUDATarget, g::Graph, steps, moves, @nospecialize(repoint))
    key = first(steps)
    copies(g.nodes[key]) && (repoint(); foreach(step -> foreach(n -> move_copy!(g, n, moves), g.nodes[step]), steps); return true)
    key in g.recorded && (repoint(); return record_alone!(target, g, steps))
    known = all(m -> haskey(g.slots, (key, m.value)) && alignment(m.to) in g.aligned[(key, m.value)], moves)
    known || return learn!(target, g, steps, moves, repoint)
    repoint()
    foreach(step -> patch!(g, step, key, moves), steps)
    true
end

# Whether a step is copies alone, as an input saved apart or a staged result
# copied into its argument: a copy names its addresses in its parameters,
# and nothing need be learned.
copies(nodes) = !isempty(nodes) && all(n -> n isa Node && n.kind == CUDACore.CU_GRAPH_NODE_TYPE_MEMCPY, nodes)

# The copy reads and writes where its source and destination moved, if they did.
function move_copy!(g::Graph, n::Node, moves)
    p = n.params::CUDACore.CUDA_MEMCPY3D
    src, dst = moved(moves, p.srcDevice, p.srcXInBytes), moved(moves, p.dstDevice, p.dstXInBytes)
    (src, dst) == (p.srcDevice, p.dstDevice) && return
    fields = map(f -> f === :srcDevice ? src : f === :dstDevice ? dst : getfield(p, f), fieldnames(CUDACore.CUDA_MEMCPY3D))
    n.params = CUDACore.CUDA_MEMCPY3D(fields...)
    CUDACore.cuGraphExecMemcpyNodeSetParams(g.exec, n.node, Ref(n.params), CUDACore.context())
end

# A copy's base address, which with `offset` bytes is into a value that
# moved, moved with it.
function moved(moves, base, offset)
    at = UInt(base) + offset
    i = findfirst(m -> m.from <= at < m.from + m.bytes, moves)
    i === nothing ? base : typeof(base)(UInt(base) + moves[i].to - moves[i].from)
end

# Write where each value moved into the words of the step's kernels that
# hold its address, and launch the kernels so.
function patch!(g::Graph, step, key, moves)
    touched = Int[]
    for m in moves, (n, a, byte, offset) in g.slots[(key, m.value)]
        bytes = g.nodes[step][n].arguments[a]
        GC.@preserve bytes unsafe_store!(Ptr{UInt64}(pointer(bytes, byte)), UInt64(Int(m.to) + offset))
        n in touched || push!(touched, n)
    end
    foreach(n -> relaunch!(g, g.nodes[step][n]), touched)
end

# Record the launch alone before and after it is pointed where `moves` say,
# and find where each value's address is: every 8-byte word of its kernels'
# arguments that changed must have changed by what one value moved, from near
# where the value was (an address into it, its end, or rounded down from its
# start), and hold in the graph what it held alone. Recorded one after the
# other, the launch's arguments differ in nothing else: what a library leaves
# unset in them, as the bytes of the host stack cuBLAS builds them on, which
# differ between the graph and a recording alone, stays as the graph has it.
# A launch with other words changed is recorded alone at each move from then
# on. Its kernels and other nodes must be as they were.
Base.@nospecializeinfer function learn!(target, g::Graph, steps, moves, @nospecialize(repoint))
    key = first(steps)
    old, (before,) = steps_recorded(target, g.steps[key:key])
    repoint()
    new, (after,) = steps_recorded(target, g.steps[key:key])
    try
        same(before, after) && all(step -> same(g.nodes[step], after), steps) || return false
        found = Dict(m.value => Tuple{Int, Int, Int, Int}[] for m in moves)
        exact = true
        for (n, (a, b)) in enumerate(zip(before, after))
            a isa Kernel || continue
            for (j, (x, y)) in enumerate(zip(a.arguments, b.arguments))
                x == y && continue
                for byte in 1:8:length(x)
                    last = min(byte + 7, length(x))
                    x[byte:last] == y[byte:last] && continue
                    word = last - byte == 7 ? reinterpret(UInt64, x[byte:last])[1] : nothing
                    i = word === nothing ? nothing : moved_by(moves, word, reinterpret(UInt64, y[byte:last])[1])
                    held = i !== nothing && all(step -> g.nodes[step][n].arguments[j][byte:last] == x[byte:last], steps)
                    held ? push!(found[moves[i].value], (n, j, byte, Int(word - moves[i].from))) : (exact = false)
                end
            end
        end
        if !exact
            push!(g.recorded, key)
            foreach(step -> take_record!(g, g.nodes[step], after), steps)
            return true
        end
        for m in moves
            g.slots[(key, m.value)] = found[m.value]
            push!(get!(() -> Set([alignment(m.from)]), g.aligned, (key, m.value)), alignment(m.to))
        end
        foreach(step -> patch!(g, step, key, moves), steps)
        true
    finally
        finalize(old)
        finalize(new)
    end
end

# The launch recorded alone, its kernels' arguments in each of its steps
# taken from the record.
function record_alone!(target, g::Graph, steps)
    graph, (fresh,) = steps_recorded(target, g.steps[first(steps):first(steps)])
    try
        all(step -> same(g.nodes[step], fresh), steps) || return false
        foreach(step -> take_record!(g, g.nodes[step], fresh), steps)
        true
    finally
        finalize(graph)
    end
end

# Whether a step recorded again launches the same kernels, and has the same
# other nodes, as the executable graph's.
same(old, fresh) = alike(Vector{Any}[old], Vector{Any}[fresh]) &&
    all(((a, b),) -> a isa Kernel || (a.params !== nothing && a.params == b.params), zip(old, fresh))

# The executable graph's kernels of a step take their arguments from a record of it.
take_record!(g, old, fresh) = foreach(((a, b),) -> a isa Kernel && a.arguments != b.arguments && (adopt!(a, b); relaunch!(g, a)), zip(old, fresh))

# The move a word changed by, from near where its value was: within a page
# of it, so that an address rounded down from its start or its end counts.
function moved_by(moves, before, after)
    near(m) = m.from - min(m.from, 4096) <= before <= m.from + m.bytes + 4096
    by(m) = after - before == m.to - m.from
    something(findfirst(m -> by(m) && m.from <= before < m.from + m.bytes, moves), findfirst(m -> by(m) && near(m), moves), Some(nothing))
end

Tempest.Compiler.replay(::CUDATarget, g::Graph) = CUDACore.launch(g.exec)
Tempest.Compiler.replay_segment(target::CUDATarget, s::Own, g::Graph) =
    Tempest.Compiler.on_device(() -> CUDACore.launch(g.exec), target, s.device)

function Tempest.Compiler.replay_segment(target::CUDATarget, l::Lane, steps::Vector{Tempest.Compiler.Scheduled})
    if length(steps) == 1
        s = steps[1]
        c = s.step.run
        if c isa Crossing{Staging} && sizeof(c.to) <= CHUNK
            st = c.way
            bytes = sizeof(c.to)
            host = pointer(st.host[1])
            Tempest.Compiler.on_device(target, l.from) do
                for e in s.waits
                    CUDACore.cuStreamWaitEvent(l.out, e, 0)
                end
                CUDACore.cuStreamWaitEvent(l.out, st.uploaded[1], 0)
                CUDACore.cuMemcpyDtoHAsync_v2(host, c.from_address + c.offset, bytes, l.out)
                CUDACore.cuEventRecord(st.downloaded[1], l.out)
            end
            Tempest.Compiler.on_device(target, l.to) do
                CUDACore.cuStreamWaitEvent(l.upload, st.downloaded[1], 0)
                CUDACore.cuMemcpyHtoDAsync_v2(c.to_address, host, bytes, l.upload)
                CUDACore.cuEventRecord(st.uploaded[1], l.upload)
                s.signal === nothing || CUDACore.cuEventRecord(s.signal, l.upload)
            end
            return nothing
        elseif c isa Crossing{Direct}
            d = c.way
            reader = Tempest.Compiler.on_device(CUDACore.context, target, l.to)
            Tempest.Compiler.on_device(target, l.from) do
                for e in s.waits
                    CUDACore.cuStreamWaitEvent(l.out, e, 0)
                end
                CUDACore.cuMemcpyPeerAsync(c.to_address, reader, c.from_address + c.offset, CUDACore.context(), sizeof(c.to), l.out)
                CUDACore.cuEventRecord(d.copied, l.out)
            end
            Tempest.Compiler.on_device(target, l.to) do
                CUDACore.cuStreamWaitEvent(l.upload, d.copied, 0)
                s.signal === nothing || CUDACore.cuEventRecord(s.signal, l.upload)
            end
            return nothing
        end
    end
    Tempest.Compiler.on_stream(() -> Tempest.Compiler.replay(target, steps), target, l)
end
# A graph released is destroyed, and what it launches is let go with it: kept
# in `GRAPHS` until the graph is collected and the table next read, a timed
# claim's launch held its decider's workspace past the decider.
Tempest.Compiler.release(::CUDATarget, g::Graph) = (finalize(g); delete!(GRAPHS, g); nothing)

# Iterated rather than collected: `collect` sizes its result first, and a
# graph the collector freed meanwhile, which iteration skips, left a slot
# of it undefined.
__init__() = atexit(() -> foreach(finalize, keys(GRAPHS)))

# Device seconds of one launch among a captured graph's, its data in memory
# rather than in the cache, as a step finds the weights it reads once: the
# minimum over samples of its graph replayed alone after the cache is
# cleared, less what timing a replay alone adds (`replay_overhead`).
# Replayed back to back instead, as it was, a launch whose data fit the
# cache was timed from it: on GB10, a decoding step's output projection, 21
# MB of weights, at 25 μs where reading them from memory takes 93, and its
# tiles were ranked at the cache's rate. Timings run one at a time (see
# `time_launch`), so the cache's clearing and the replay's overhead below are
# made and read by one timing at a time.
Tempest.Compiler.time_launch(target::CUDATarget, launch) = Tempest.Compiler.on_device(() -> timed_launch(target, launch), target)

# A crossing timed on a lane and between buffers of its own: the minimum over
# samples, each from an event the lane records before the crossing to one
# after it, as a call's beginning and end bracket a lane's work (see
# `walk`), so that the time holds the wait across devices that starts it.
# Before each sample the reader's stream is held by launches that clear its
# cache, about 120 μs of them on an H100, so that the host has launched the
# crossing before its start is recorded and the time is the devices' alone:
# timed as the host launched it, a crossing of 1 MiB from the first of two
# H100s to the second took 19 to 29 μs, and held, 23.0 to 23.7. The first
# sample, which finds the reader's grant to the source's pool and the
# staging new, is left out.
const CROSSING_HOLDS = 4

function Tempest.Compiler.time_crossing(target::CUDATarget, from::Int, to::Int, bytes::Int; samples = 10)
    on(f, device) = Tempest.Compiler.on_device(f, target, device)
    source = on(() -> Tempest.Compiler.allocate(target, UInt8, bytes), from)
    copy = on(() -> Tempest.Compiler.allocate(target, UInt8, bytes), to)
    # What the task's streams launched is done before a lane copies, as a call's beginning has it.
    foreach(device -> on(CUDACore.synchronize, device), (from, to))
    out = on(() -> Tempest.Compiler.link(target, from), from)
    lane = on(() -> Tempest.Compiler.lane(target, from, to, out), to)
    crossing = on(() -> Tempest.Compiler.crossing(target, copy, source, 2 => 1, 0), to)
    events = on(() -> [(CUDACore.CuEvent(), CUDACore.CuEvent()) for _ in 0:samples], to)
    seconds = Tempest.Compiler.on_stream(target, lane) do
        for (start, stop) in events
            foreach(_ -> clear_cache!(), 1:CROSSING_HOLDS)
            Tempest.Compiler.record!(target, lane, start)
            Tempest.Compiler.wait!(target, lane, start)
            crossing()
            Tempest.Compiler.record!(target, lane, stop)
        end
        CUDACore.synchronize(last(last(events)))
        Float64(minimum(((start, stop),) -> CUDACore.elapsed(start, stop), events[2:end]))
    end
    on(() -> CUDACore.unsafe_free!(source), from)
    on(() -> CUDACore.unsafe_free!(copy), to)
    seconds
end

# A launch timed, `n` times over as the steps of a graph, on the target's
# device, where its timing runs.
function timed_steps(target, launch, n)
    d = Tempest.Compiler.home_device(target)
    fill(Tempest.Compiler.Scheduled(Tempest.Compiler.Step(launch, d), Tempest.Compiler.stream(target, d), Any[], nothing), n)
end

function timed_launch(target, launch)
    launch()
    CUDACore.synchronize()
    once = CUDACore.@elapsed launch()
    g = Tempest.Compiler.capture(target, timed_steps(target, launch, 1), launch)
    t = cleared(target, g; samples = clamp(round(Int, 1.0e-2 / max(once, 1.0e-6)), 3, 20))
    Tempest.Compiler.release(target, g)
    t - replay_overhead(target)
end

# The minimum over samples of graph `g` replayed after the cache is cleared,
# each between events, all enqueued before waiting once, as Triton's
# `do_bench` times them.
function cleared(target, g; samples = 20)
    events = [(CUDACore.CuEvent(), CUDACore.CuEvent()) for _ in 1:samples]
    for (start, stop) in events
        clear_cache!()
        CUDACore.record(start)
        Tempest.Compiler.replay(target, g)
        CUDACore.record(stop)
    end
    CUDACore.synchronize(last(last(events)))
    minimum(((start, stop),) -> CUDACore.elapsed(start, stop), events)
end

# Read the `n` words of `a`, storing their fold only where zeros could not
# give it, so that the reads are kept. It has a floor kernel's arguments, so
# that it is compiled once and kept in the kernel cache (`floor_function`),
# not compiled in each session, which cost the first timing 6 s.
function read_through((a, sink), n)
    i = (CUDACore.blockIdx().x - 1) * CUDACore.blockDim().x + CUDACore.threadIdx().x
    stride = CUDACore.gridDim().x * CUDACore.blockDim().x
    s = UInt32(0)
    while i <= n
        s ⊻= @inbounds a[i]
        i += stride
    end
    s == typemax(UInt32) && (@inbounds sink[1] = s)
    return
end

# The launch that clears each device's cache and its buffers, made on first
# need, within a timing on the device: timings run one at a time in the
# process, as when this held one device's.
const CLEARING = Dict{CUDACore.CuDevice, Any}()

# Clear the cache, reading a buffer twice its size through it. Nvbench and
# Triton's `do_bench` clear it by writing one, which leaves it dirty: a
# launch is then timed writing it back, the output projection at 160 μs.
clear_cache!() = first(get!(clearing, CLEARING, CUDACore.device()))()

function clearing()
    bytes = CUDACore.attribute(CUDACore.device(), CUDACore.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
    a, sink = CUDACore.zeros(UInt32, 2bytes ÷ 4), CUDACore.zeros(UInt32, 1)
    args = CUDACore.cudaconvert((a, sink))
    (FloorLaunch(floor_function(read_through, (args, length(a)))..., (args, length(a)), 1024, 256, Int[]), a, sink)
end

# What timing one replay alone adds to the seconds of its launch among a
# graph's: an empty kernel's replay timed so, 2.5 μs on GB10, less its
# seconds in a graph of a millisecond of them, 0.43. Measured once a
# session, within the first timing, and the Float64 kept returned the first
# time as every time after, so that each launch timed less it is a Float64,
# the first too.
const OVERHEAD = Ref(NaN)

function replay_overhead(target)
    isnan(OVERHEAD[]) || return OVERHEAD[]
    empty = blank_launch()
    g = Tempest.Compiler.capture(target, timed_steps(target, empty, 1), empty)
    alone = cleared(target, g)
    Tempest.Compiler.release(target, g)
    OVERHEAD[] = alone - batched(target, empty)
    OVERHEAD[]
end

# Device seconds of one launch in a captured graph of about a millisecond of
# them, replayed: the minimum over samples.
function batched(target, launch; samples = 5)
    launch()
    CUDACore.synchronize()
    once = CUDACore.@elapsed launch()
    repetitions = clamp(round(Int, 1.0e-3 / max(once, 1.0e-6)), 1, 100)
    g = Tempest.Compiler.capture(target, timed_steps(target, launch, repetitions), launch)
    Tempest.Compiler.replay(target, g)
    t = minimum(_ -> CUDACore.@elapsed(Tempest.Compiler.replay(target, g)), 1:samples) / repetitions
    Tempest.Compiler.release(target, g)
    t
end

# Nothing, launched to time the gap between launches; a floor kernel, as
# `read_through` is.
blank(_, _) = nothing

blank_launch() = FloorLaunch(floor_function(blank, ((), 1))..., ((), 1), 1, 1, Int[])

# Half a microsecond between launches in a captured graph: GB10's 0.47. Ten
# times as long or a tenth changes one plan of the corpus's.
const LAUNCH = 5.0e-7

# The memory's peak: its transfers a second per pin, a bit each, over the
# bus's pins; and what the cache holds twice as fast, as GB10 copies 4 MiB at
# 476 GB/s and 256 MiB at 245. A discrete device reports its memory's clock,
# which transfers twice a cycle; an integrated one, the system's memory, as
# GB10 its LPDDR5X's transfer rate, 8533 MT/s over 256 pins, 273 GB/s.
function Tempest.Compiler.device_rates(target::CUDATarget)
    device = CUDACore.CuDevice(Tempest.Compiler.home_device(target))
    attribute(a) = Float64(CUDACore.attribute(device, a))
    transfers = (attribute(CUDACore.DEVICE_ATTRIBUTE_INTEGRATED) == 1 ? 1 : 2) * 1.0e3 * attribute(CUDACore.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
    bandwidth = transfers * attribute(CUDACore.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH) / 8
    (launch = LAUNCH, cached = 2bandwidth, bandwidth,
     cache = attribute(CUDACore.DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
     blocks = attribute(CUDACore.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
end

# A fold by key's items run at once: a sum's add atomically, a max's takes the atomic max.
Tempest.Compiler.accumulate!(::Tempest.Compiler.IR.SumFold, buffer::CUDACore.CuDeviceArray, i, v) = (CUDACore.@atomic buffer[i] += v; nothing)
Tempest.Compiler.accumulate!(::Tempest.Compiler.IR.MaxFold, buffer::CUDACore.CuDeviceArray, i, v) = (CUDACore.@atomic buffer[i] = max(buffer[i], v); nothing)

function Tempest.Compiler.floor_launch(::CUDATarget, k::Tempest.Compiler.ScalarKernel, args)
    k.split === nothing || return split_launch(k, args)
    f = Tempest.Compiler.generated(:(function (buffers, n)
        lin = ($(CUDACore.blockIdx)().x - 1) * $(CUDACore.blockDim)().x + $(CUDACore.threadIdx)().x - 1
        lin < n || return
        $(k.body)
        return
    end))
    args = CUDACore.cudaconvert(args)
    threads = min(THREADS, k.items)
    FloorLaunch(floor_function(f, (args, k.items))..., (args, k.items), cld(k.items, threads), threads, k.slots)
end

# A split kernel's launch: a block per part of `side` neighbouring items, a
# thread per lane of each, the items along the block's first axis, so that a
# warp's threads read neighbouring elements whether the items or the positions
# are neighbours. No thread returns early, since a part's lanes merge their
# states together.
function split_launch(k, args)
    f = Tempest.Compiler.generated(:(function (buffers, n, parts)
        block, part = divrem(Int($(CUDACore.blockIdx)().x) - 1, parts)
        lin = block * Int($(CUDACore.blockDim)().x) + Int($(CUDACore.threadIdx)().x) - 1
        lane, lanes = Int($(CUDACore.threadIdx)().y) - 1, Int($(CUDACore.blockDim)().y)
        $(k.body)
        return
    end))
    args = CUDACore.cudaconvert(args)
    arguments = (args, k.items, k.split.parts)
    FloorLaunch(floor_function(f, arguments)..., arguments, (k.items ÷ k.split.side) * k.split.parts, (k.split.side, k.split.lanes), k.slots)
end

# Lanes that keep a multiprocessor busy, by GB10's measure: a fold split over
# fewer moves its bytes more slowly, and over more merges more parts.
const RESIDENT_LANES = 1024

# Positions an item's thread folds alone however few the items: a split's
# merges and its launch per phase cost more than so short a sweep, the 32
# positions of each of 8192 columns 18 μs where a thread per column takes 4.
const SHORT_FOLD = 64

# Parts an item splits into at most, so that the launch after merges their
# states in a few loads per lane.
const MAXIMUM_PARTS = 1024

# Items a block holds side by side at most: a warp's, whose threads then read
# neighbouring items' elements at once.
const SIDE = 32

# The multiprocessors of each device, asked once.
const MULTIPROCESSORS = Tempest.Compiler.SessionTable{CUDACore.CuDevice, Int}()

function multiprocessors()
    d = CUDACore.device()
    get!(() -> CUDACore.attribute(d, CUDACore.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), MULTIPROCESSORS, d)
end

# Items too few to keep the device busy, one thread each, have their positions
# dealt among the lanes that would: as many as they have positions to fold
# four or more each, a part's lanes a power of two, so that they merge by
# halves, and a block of at most `THREADS`. Neighbouring items in memory are
# side by side in a block, as many of a warp's as divide them, so that a warp
# reads neighbouring elements; otherwise a block is one item's part, a warp of
# lanes at least, which read neighbouring positions.
Tempest.Compiler.floor_lanes(::CUDATarget) = SIDE

function Tempest.Compiler.floor_split(::CUDATarget, items::Int, positions::Int, adjacent::Bool)
    resident = RESIDENT_LANES * multiprocessors()
    (items == 0 || items >= resident || positions <= SHORT_FOLD) && return nothing
    wanted = min(cld(resident, items), cld(positions, 4))
    side = adjacent ? gcd(items, SIDE) : 1
    lanes = clamp(prevpow(2, wanted), cld(SIDE, side), THREADS ÷ side)
    Tempest.Compiler.Split(clamp(wanted ÷ lanes, 1, MAXIMUM_PARTS), lanes, side)
end

# A part's lanes merge their states through shared memory, the first half of
# those holding one merging the second's at each step, until the first lane
# holds the part's; then every lane reads it. Items side by side merge apart.
function Tempest.Compiler.merge_lanes(fold, state::S, ::CUDACore.CuDeviceArray) where {S}
    shared = CUDACore.CuStaticSharedArray(S, THREADS)
    side, item, lane = CUDACore.blockDim().x, CUDACore.threadIdx().x, CUDACore.threadIdx().y
    at(lane) = (lane - 1) * side + item
    holding = CUDACore.blockDim().y
    @inbounds shared[at(lane)] = state
    while holding > 1
        CUDACore.sync_threads()
        holding >>= 1
        lane <= holding && (@inbounds shared[at(lane)] = Tempest.Compiler.IR.fold_combine(fold, shared[at(lane)], shared[at(lane + holding)]))
    end
    CUDACore.sync_threads()
    merged = @inbounds shared[item]
    # The next merge writes where this one is read.
    CUDACore.sync_threads()
    merged
end

# A floor kernel and its exception slot, from the kernel cache or compiled and
# kept. A kernel that refers to Julia values in the session (relocations) is
# compiled once a session and kept out of the cache. Its key leaves Tempest's
# code out, as a tile kernel's does: the kernel is kept with what its
# compilation used of that code (see `floor_dependencies`), so that an edit to
# Tempest compiles again only the kernels whose code it changed.
function floor_function(@nospecialize(f), @nospecialize(arguments::Tuple))
    Base.issingletontype(typeof(f)) || error("a floor kernel captures values, which its launch does not pass")
    tt = Tuple{map(typeof, arguments)...}
    device = CUDACore.device()
    key = Tempest.Compiler.content_key("CUDA kernel", f, tt, CUDACore.capability(device), CUDACore.GPUCompiler,
        CUDACore.CUDA_Compiler_jll, Base.libllvm_version; checked = true)
    entry, binary = Tempest.Compiler.cached_kernel(key) do
        compiled, dependencies = Base.invokelatest(f, tt) do f, tt
            job = CUDACore.CompilerJob(CUDACore.methodinstance(typeof(f), tt), CUDACore.compiler_config(device))
            Base.@lock CUDACore.cufunction_lock (CUDACore.compile_or_lookup(job), floor_dependencies(job))
        end
        isempty(compiled.relocations.records) &&
            return Tempest.Compiler.store_kernel(key, compiled.entry, compiled.image; dependencies)
        Tempest.Compiler.uncached_kernel(compiled.entry, compiled)
    end
    # A kernel with relocations is the compiled kernel itself, and not an image.
    image, relocations = binary isa Vector{UInt8} ? (binary, CUDACore.GPUCompiler.Relocations()) : (binary.image, binary.relocations)
    fun = CUDACore.link_kernel(image, entry, relocations)
    # The cache keeps a kernel's image without the table of its throw sites:
    # such a kernel reports an exception without its name.
    sites = binary isa Vector{UInt8} ? CUDACore.GPUCompiler.ExceptionSite[] : binary.exception_sites
    fun, CUDACore.create_exceptions!(fun.mod, sites)
end

# What a floor kernel's compilation used, as a tile kernel's (see
# `Tempest.Compiler.dependencies`): read from the code instances the
# compiler's inference left under its job's owner, the kernel's own and those
# its edges name, its calls dispatched in the job's method table. Nothing
# where inference left none, and the kernel is not kept.
function floor_dependencies(job)
    cache = Core.Compiler.WorldView(Core.Compiler.InternalCodeCache(CUDACore.GPUCompiler.cache_owner(job)), job.world)
    lookup(mi) = Core.Compiler.get(cache, mi, nothing)
    code = lookup(job.source)
    code === nothing ? nothing : Tempest.Compiler.dependencies(code, lookup, CUDACore.GPUCompiler.method_table(job))
end

"""
A launch of a floor kernel on fixed arguments. Its parameters are those CUDA.jl
gives a kernel: the kernel state, then each argument by value, the first the
kernel's buffers, the first of them those of the values it reads and stores,
in `values`.
"""
struct FloorLaunch
    fun::CuFunction
    exceptions::Any
    state::Base.RefValue{CUDACore.KernelState}
    boxes::Vector{Any}
    pointers::Vector{Ptr{Cvoid}}
    blocks::Int
    threads::Tuple{Int, Int}
    values::Vector{Int}
end

function FloorLaunch(fun, exceptions, @nospecialize(args::Tuple), blocks, threads, values)
    state = Base.RefValue(CUDACore.KernelState(exceptions..., UInt32(0)))
    boxes = Any[state; [Base.RefValue{typeof(a)}(a) for a in args]]
    FloorLaunch(fun, exceptions, state, boxes, Ptr{Cvoid}[pointer_from_objref(b) for b in boxes], blocks,
        threads isa Integer ? (threads, 1) : threads, values)
end

Tempest.Compiler.Implement.repoints(::FloorLaunch) = true

# The buffers' box holds a tuple of device arrays; one of the same type
# replaces it.
function Tempest.Compiler.Implement.repoint!(l::FloorLaunch, value, buffer)
    box = l.boxes[2]
    box[] = foldl((b, j) -> Base.setindex(b, CUDACore.cudaconvert(buffer), j), findall(==(value), l.values); init = box[])
    l
end

function (l::FloorLaunch)()
    l.state[] = CUDACore.KernelState(l.exceptions..., rand(CUDACore.launch_rng(), UInt32))
    GC.@preserve l begin
        CUDACore.cuLaunchKernel(l.fun, l.blocks, 1, 1, l.threads..., 1, 0, CUDACore.stream(), l.pointers, C_NULL)
    end
    nothing
end

## Compiled while the extension precompiles.

# The call path of a program prepared for the device, which no workload can
# run without one, compiled here once rather than in every session that calls
# a program (2.5 s of each run of the corpus's GPT step). An extension's
# workload follows Tempest's (see cuTileExt's).
using PrecompileTools: PrecompileTools
if !isdefined(PrecompileTools, :workload_enabled) || PrecompileTools.workload_enabled(Tempest)
    Tempest.Compiler.precompile_calls(CUDATarget)
    precompile(Tuple{typeof(Tempest.Compiler.on_device), Any, CUDATarget})
    precompile(Tuple{typeof(Tempest.Compiler.on_device), Any, CUDATarget, Int})
    precompile(Tuple{typeof(Tempest.Compiler.on_stream), Any, CUDATarget, Own})
    precompile(Tuple{typeof(Tempest.Compiler.on_stream), Any, CUDATarget, Lane})
    precompile(Tuple{typeof(CUDACore.device!), Tempest.Compiler.Thunk, Int})
    precompile(Tuple{typeof(CUDACore.stream!), Tempest.Compiler.Thunk, CUDACore.CuStream})
    precompile(Tuple{typeof(Tempest.Compiler.task_state), CUDATarget})
    precompile(Tuple{typeof(Tempest.Compiler.task_stream), CUDATarget})
    precompile(Tuple{typeof(Tempest.Compiler.taken), CUDATarget, Any})
    precompile(Tuple{typeof(Tempest.Compiler.stream), CUDATarget, Int})
    precompile(Tuple{typeof(Tempest.Compiler.allocate), CUDATarget, Any, Int})
    precompile(Tuple{typeof(Tempest.Compiler.upload), CUDATarget, Any})
    precompile(Tuple{typeof(Tempest.Compiler.upload!), CUDATarget, Any, Any})
    precompile(Tuple{typeof(Tempest.Compiler.download!), CUDATarget, Any, Any})
    precompile(Tuple{typeof(Tempest.Compiler.bindable), CUDATarget, Any})
    precompile(Tuple{typeof(Tempest.Compiler.pointable), CUDATarget, Any, UInt})
    MovesVec = Vector{@NamedTuple{value::Int, from::UInt, to::UInt, bytes::UInt}}
    precompile(Tuple{typeof(Tempest.Compiler.retarget!), CUDATarget, Graph, Vector{Int}, MovesVec, Any})
    precompile(Tuple{typeof(learn!), CUDATarget, Graph, Vector{Int}, MovesVec, Any})
    precompile(Tuple{typeof(patch!), Graph, Int, Int, MovesVec})
    precompile(Tuple{typeof(record_alone!), CUDATarget, Graph, Vector{Int}})
    U8Slot = SubArray{UInt8, 1, CuArray{UInt8, 1, CUDACore.DeviceMemory}, Tuple{UnitRange{Int}}, true}
    precompile(Tuple{typeof(reinterpret), Type, U8Slot})
    for T in (Float32, Float16, Int32, Int64, UInt8, Ptr{Cvoid})
        V = CuArray{T, 1, CUDACore.DeviceMemory}
        precompile(Tuple{Type{CuArray{T}}, UndefInitializer, Int})
        precompile(Tuple{Type{V}, UndefInitializer, Int})
        precompile(Tuple{typeof(copyto!), V, V})
        precompile(Tuple{typeof(copyto!), V, Vector{T}})
        precompile(Tuple{typeof(copyto!), Vector{T}, V})
        precompile(Tuple{typeof(reinterpret), Type{T}, U8Slot})
        for N in (1, 2, 3, 4)
            A = CuArray{T, N, CUDACore.DeviceMemory}
            precompile(Tuple{typeof(vec), A})
            precompile(Tuple{typeof(CUDACore.device), A})
            precompile(Tuple{typeof(Tempest.Compiler.device_of), A})
        end
    end
    precompile(Tuple{typeof(reshape), CuArray{Float32, 1, CUDACore.DeviceMemory}, Tuple{}})
    for N in (1, 2, 3, 4)
        precompile(Tuple{typeof(reshape), CuArray{Float32, 1, CUDACore.DeviceMemory}, NTuple{N, Int}})
    end
end

end
