module OptimizedAutomataImpl

using ..FiniteMPS
import ..FiniteMPS.AbstractTrees: PreOrderDFS
import ..FiniteMPS.SparseArrays: SparseMatrixCSC, sparse, spzeros, rowvals, nonzeros, nzrange, dropzeros!
import ..FiniteMPS: InteractionTree, InteractionTreeNode, SparseMPO, SparseMPOTensor, merge!, _compress2!, _compress3!

function AutomataMPO(Tree::InteractionTree{L}; compress::Int64 = 1, tol::Float64 = 1e-12) where L
    lsT, lsS = _superMPS_sparse(Tree)
    _compress0_sparse!(lsT, lsS)

    if compress == 0
        return _write_sparse_mpo_from_sparse(lsT, Tree; tol = tol)
    elseif compress == 1
        _compress1_sparse!(lsT; tol = tol)
        return _write_sparse_mpo_from_sparse(lsT, Tree; tol = tol)
    elseif compress == 2 || compress == 3
        @warn "compress = $(compress) will densify internal tensors; for very large MPO prefer compress = 0 or 1."
        denseT = _to_dense3(lsT)
        denseT = compress == 2 ? _compress2!(denseT; tol = tol) : _compress3!(denseT; tol = tol)
        return _write_sparse_mpo_from_dense(denseT, Tree; tol = tol)
    else
        @error "invalid compress level $(compress)!"
        return _write_sparse_mpo_from_sparse(lsT, Tree; tol = tol)
    end
end

function _superMPS_sparse(Tree::InteractionTree{L}) where L
    merge!(Tree)

    dict = Dict{InteractionTreeNode, Int64}()
    lsn_count = zeros(Int64, L)
    for node in PreOrderDFS(Tree.RootL)
        si, _ = node.Op
        if si == 0
            dict[node] = 1
            continue
        end
        lsn_count[si] += 1
        dict[node] = lsn_count[si]
    end
    for node in PreOrderDFS(Tree.RootR)
        si, _ = node.Op
        if si == L + 1
            dict[node] = 1
            continue
        end
        lsn_count[si] += 1
        dict[node] = lsn_count[si]
    end

    FF = Float64
    for d in values(Tree.Refs)
        for (_, v) in d
            FF = promote_type(FF, typeof(v[]))
            FF <: Complex && break
        end
        FF <: Complex && break
    end

    S_count = zeros(Int, L + 1)
    S_count[1] = lsn_count[1]
    S_count[L + 1] = lsn_count[L]
    T_count = [zeros(Int, length(Tree.Ops[si])) for si in 1:L]

    for node in PreOrderDFS(Tree.RootL)
        si, idx = node.Op
        si == 0 && continue
        T_count[si][idx] += 1
        S_count[si + 1] += length(node.children) + length(node.Intrs)
    end
    for node in PreOrderDFS(Tree.RootR)
        si, idx = node.Op
        si > L && continue
        T_count[si][idx] += 1
        S_count[si] += length(node.children)
    end

    S_I = [Vector{Int}(undef, S_count[si]) for si in 1:(L + 1)]
    S_J = [Vector{Int}(undef, S_count[si]) for si in 1:(L + 1)]
    S_V = [Vector{FF}(undef, S_count[si]) for si in 1:(L + 1)]
    S_ptr = ones(Int, L + 1)

    for j in 1:lsn_count[1]
        idx = S_ptr[1]
        S_I[1][idx] = 1
        S_J[1][idx] = j
        S_V[1][idx] = one(FF)
        S_ptr[1] += 1
    end
    for i in 1:lsn_count[L]
        idx = S_ptr[L + 1]
        S_I[L + 1][idx] = i
        S_J[L + 1][idx] = 1
        S_V[L + 1][idx] = one(FF)
        S_ptr[L + 1] += 1
    end

    T_I = Vector{Vector{Vector{Int}}}(undef, L)
    T_J = Vector{Vector{Vector{Int}}}(undef, L)
    T_V = Vector{Vector{Vector{FF}}}(undef, L)
    T_ptr = Vector{Vector{Int}}(undef, L)
    for si in 1:L
        nops = length(Tree.Ops[si])
        T_I[si] = [Vector{Int}(undef, T_count[si][k]) for k in 1:nops]
        T_J[si] = [Vector{Int}(undef, T_count[si][k]) for k in 1:nops]
        T_V[si] = [Vector{FF}(undef, T_count[si][k]) for k in 1:nops]
        T_ptr[si] = ones(Int, nops)
    end

    for node in PreOrderDFS(Tree.RootL)
        si, idx = node.Op
        si == 0 && continue
        i = dict[node]

        tidx = T_ptr[si][idx]
        T_I[si][idx][tidx] = i
        T_J[si][idx][tidx] = i
        T_V[si][idx][tidx] = one(FF)
        T_ptr[si][idx] += 1

        for ch in node.children
            j = dict[ch]
            sidx = S_ptr[si + 1]
            S_I[si + 1][sidx] = i
            S_J[si + 1][sidx] = j
            S_V[si + 1][sidx] = one(FF)
            S_ptr[si + 1] += 1
        end

        for ch in node.Intrs
            j = dict[ch.LeafR]
            sidx = S_ptr[si + 1]
            S_I[si + 1][sidx] = i
            S_J[si + 1][sidx] = j
            S_V[si + 1][sidx] = FF(ch.ref[])
            S_ptr[si + 1] += 1
        end
    end

    for node in PreOrderDFS(Tree.RootR)
        si, idx = node.Op
        si > L && continue
        i = dict[node]

        tidx = T_ptr[si][idx]
        T_I[si][idx][tidx] = i
        T_J[si][idx][tidx] = i
        T_V[si][idx][tidx] = one(FF)
        T_ptr[si][idx] += 1

        for ch in node.children
            j = dict[ch]
            sidx = S_ptr[si]
            S_I[si][sidx] = j
            S_J[si][sidx] = i
            S_V[si][sidx] = one(FF)
            S_ptr[si] += 1
        end
    end

    lsS = Vector{SparseMatrixCSC{FF, Int}}(undef, L + 1)
    lsS[1] = sparse(S_I[1], S_J[1], S_V[1], 1, lsn_count[1])
    for si in 2:L
        lsS[si] = sparse(S_I[si], S_J[si], S_V[si], lsn_count[si - 1], lsn_count[si])
    end
    lsS[L + 1] = sparse(S_I[L + 1], S_J[L + 1], S_V[L + 1], lsn_count[L], 1)

    lsT = Vector{Vector{SparseMatrixCSC{FF, Int}}}(undef, L)
    for si in 1:L
        n = lsn_count[si]
        nops = length(Tree.Ops[si])
        lsT[si] = Vector{SparseMatrixCSC{FF, Int}}(undef, nops)
        for k in 1:nops
            lsT[si][k] = sparse(T_I[si][k], T_J[si][k], T_V[si][k], n, n)
        end
    end

    return lsT, lsS
end

function _compress0_sparse!(lsT::Vector{<:Vector{<:SparseMatrixCSC}}, lsS::Vector{<:SparseMatrixCSC})
    L = length(lsT)
    for k in eachindex(lsT[1])
        lsT[1][k] = lsS[1] * lsT[1][k]
    end
    for k in eachindex(lsT[end])
        lsT[end][k] = lsT[end][k] * lsS[end]
    end
    for i in 1:(L - 1)
        if size(lsS[i + 1], 1) <= size(lsS[i + 1], 2)
            for k in eachindex(lsT[i + 1])
                lsT[i + 1][k] = lsS[i + 1] * lsT[i + 1][k]
            end
        else
            for k in eachindex(lsT[i])
                lsT[i][k] = lsT[i][k] * lsS[i + 1]
            end
        end
    end
    return lsT
end

function _compress1_sparse!(lsT::Vector{<:Vector{<:SparseMatrixCSC}}; tol::Float64 = 1e-12)
    L = length(lsT)
    for si in reverse(2:L)
        lsT[si], group, coeff, nnew = _merge_proportional_rows_site_map(lsT[si]; tol = tol)
        for k in eachindex(lsT[si - 1])
            lsT[si - 1][k] = _remap_columns_sum(lsT[si - 1][k], group, coeff, nnew)
        end
    end
    for si in 1:(L - 1)
        lsT[si], group, coeff, nnew = _merge_proportional_cols_site_map(lsT[si]; tol = tol)
        for k in eachindex(lsT[si + 1])
            lsT[si + 1][k] = _remap_rows_sum(lsT[si + 1][k], group, coeff, nnew)
        end
    end
    return lsT
end

_site_hcat(lsTk::Vector{<:SparseMatrixCSC}) = length(lsTk) == 1 ? lsTk[1] : hcat(lsTk...)
_site_vcat(lsTk::Vector{<:SparseMatrixCSC}) = length(lsTk) == 1 ? lsTk[1] : vcat(lsTk...)

function _split_hcat(T::SparseMatrixCSC{Tv, Int}, nops::Int, blockcols::Int) where Tv
    out = Vector{SparseMatrixCSC{Tv, Int}}(undef, nops)
    for k in 1:nops
        c1 = (k - 1) * blockcols + 1
        c2 = k * blockcols
        out[k] = T[:, c1:c2]
    end
    return out
end

function _split_vcat(T::SparseMatrixCSC{Tv, Int}, blockrows::Int, nops::Int) where Tv
    out = Vector{SparseMatrixCSC{Tv, Int}}(undef, nops)
    for k in 1:nops
        r1 = (k - 1) * blockrows + 1
        r2 = k * blockrows
        out[k] = T[r1:r2, :]
    end
    return out
end

function _col_norm2(A::SparseMatrixCSC, j::Int)
    vals = nonzeros(A)
    s = 0.0
    for p in nzrange(A, j)
        s += abs2(vals[p])
    end
    return s
end

struct _CSRRowView{Tv}
    rowptr::Vector{Int}
    colidx::Vector{Int}
    nzval::Vector{Tv}
end

function _csr_row_view(A::SparseMatrixCSC{Tv, Int}) where Tv
    m, n = size(A)
    rows = rowvals(A)
    vals = nonzeros(A)
    nnzA = length(vals)
    counts = zeros(Int, m)
    @inbounds for j in 1:n
        for p in nzrange(A, j)
            counts[rows[p]] += 1
        end
    end
    rowptr = Vector{Int}(undef, m + 1)
    rowptr[1] = 1
    @inbounds for i in 1:m
        rowptr[i + 1] = rowptr[i] + counts[i]
    end
    nextptr = copy(rowptr)
    colidx = Vector{Int}(undef, nnzA)
    nzval = Vector{Tv}(undef, nnzA)
    @inbounds for j in 1:n
        for p in nzrange(A, j)
            i = rows[p]
            q = nextptr[i]
            colidx[q] = j
            nzval[q] = vals[p]
            nextptr[i] = q + 1
        end
    end
    return _CSRRowView(rowptr, colidx, nzval)
end

function _row_norm2(view::_CSRRowView, i::Int)
    s = 0.0
    @inbounds for p in view.rowptr[i]:(view.rowptr[i + 1] - 1)
        s += abs2(view.nzval[p])
    end
    return s
end

function _proportional_coeff_rows(view::_CSRRowView{Tv}, i::Int, k::Int, n2i::Float64, n2k::Float64, tol::Float64) where Tv
    (n2i <= tol^2 || n2k <= tol^2) && return nothing
    ri1 = view.rowptr[i]
    ri2 = view.rowptr[i + 1] - 1
    rk1 = view.rowptr[k]
    rk2 = view.rowptr[k + 1] - 1
    (ri2 - ri1) == (rk2 - rk1) || return nothing
    colidx = view.colidx
    vals = view.nzval
    dotik = zero(Tv)
    @inbounds for (pi, pk) in zip(ri1:ri2, rk1:rk2)
        colidx[pi] == colidx[pk] || return nothing
        dotik += conj(vals[pi]) * vals[pk]
    end
    abs(abs(dotik) / sqrt(n2i * n2k) - 1.0) < tol || return nothing
    return dotik / n2i
end

function _proportional_coeff_cols(A::SparseMatrixCSC, j::Int, k::Int, n2j::Float64, n2k::Float64, tol::Float64)
    (n2j <= tol^2 || n2k <= tol^2) && return nothing
    rows = rowvals(A)
    vals = nonzeros(A)
    rngj = nzrange(A, j)
    rngk = nzrange(A, k)
    length(rngj) == length(rngk) || return nothing
    dotjk = zero(eltype(A))
    @inbounds for (pj, pk) in zip(rngj, rngk)
        rows[pj] == rows[pk] || return nothing
        dotjk += conj(vals[pj]) * vals[pk]
    end
    abs(abs(dotjk) / sqrt(n2j * n2k) - 1.0) < tol || return nothing
    return dotjk / n2j
end

_coeff_consistent(c1, c2, tol::Float64) = abs(c1 - c2) <= tol * max(1.0, abs(c1), abs(c2))

function _proportional_coeff_cols_site(mats::Vector{<:SparseMatrixCSC}, j::Int, k::Int, norm2::AbstractVector{<:AbstractVector{<:Real}}, tol::Float64)
    coeff = nothing
    for (A, n2) in zip(mats, norm2)
        n2j = n2[j]
        n2k = n2[k]
        if n2j <= tol^2 && n2k <= tol^2
            continue
        elseif n2j <= tol^2 || n2k <= tol^2
            return nothing
        end
        coeff_i = _proportional_coeff_cols(A, j, k, n2j, n2k, tol)
        coeff_i === nothing && return nothing
        if isnothing(coeff)
            coeff = coeff_i
        elseif !_coeff_consistent(coeff, coeff_i, tol)
            return nothing
        end
    end
    return coeff
end

function _proportional_coeff_rows_site(views::Vector{<:_CSRRowView}, i::Int, k::Int, norm2::AbstractVector{<:AbstractVector{<:Real}}, tol::Float64)
    coeff = nothing
    for (view, n2) in zip(views, norm2)
        n2i = n2[i]
        n2k = n2[k]
        if n2i <= tol^2 && n2k <= tol^2
            continue
        elseif n2i <= tol^2 || n2k <= tol^2
            return nothing
        end
        coeff_i = _proportional_coeff_rows(view, i, k, n2i, n2k, tol)
        coeff_i === nothing && return nothing
        if isnothing(coeff)
            coeff = coeff_i
        elseif !_coeff_consistent(coeff, coeff_i, tol)
            return nothing
        end
    end
    return coeff
end

function _merge_proportional_rows_site_map(lsTk::Vector{<:SparseMatrixCSC{Tv, Int}}; tol::Float64 = 1e-12) where Tv
    m = size(lsTk[1], 1)
    rowviews = map(_csr_row_view, lsTk)
    norm2_blocks = [[_row_norm2(view, i) for i in 1:m] for view in rowviews]
    norm2 = [sum(n2[j] for n2 in norm2_blocks) for j in 1:m]
    skip = falses(m)
    reps = Int[]
    group = zeros(Int, m)
    coeff = zeros(Tv, m)
    for i in 1:m
        skip[i] && continue
        if norm2[i] <= tol^2
            skip[i] = true
            continue
        end
        push!(reps, i)
        g = length(reps)
        group[i] = g
        coeff[i] = one(Tv)
        skip[i] = true
        for k in (i + 1):m
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            c = _proportional_coeff_rows_site(rowviews, i, k, norm2_blocks, tol)
            c === nothing && continue
            group[k] = g
            coeff[k] = c
            skip[k] = true
        end
    end
    reduced = [isempty(reps) ? spzeros(Tv, 0, size(Tk, 2)) : Tk[reps, :] for Tk in lsTk]
    return reduced, group, coeff, length(reps)
end

function _merge_proportional_rows_site(lsTk::Vector{<:SparseMatrixCSC{Tv, Int}}; tol::Float64 = 1e-12) where Tv
    m = size(lsTk[1], 1)
    rows_as_cols = map(Tk -> sparse(transpose(Tk)), lsTk)
    norm2_blocks = [[_col_norm2(A, j) for j in 1:m] for A in rows_as_cols]
    norm2 = [sum(n2[j] for n2 in norm2_blocks) for j in 1:m]
    skip = falses(m)
    reps = Int[]
    I = Int[]
    J = Int[]
    V = Tv[]
    for i in 1:m
        skip[i] && continue
        if norm2[i] <= tol^2
            skip[i] = true
            continue
        end
        push!(reps, i)
        g = length(reps)
        push!(I, i)
        push!(J, g)
        push!(V, one(Tv))
        for k in (i + 1):m
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            coeff = _proportional_coeff_cols_site(rows_as_cols, i, k, norm2_blocks, tol)
            coeff === nothing && continue
            push!(I, k)
            push!(J, g)
            push!(V, coeff)
            skip[k] = true
        end
    end
    reduced = [isempty(reps) ? spzeros(Tv, 0, size(Tk, 2)) : Tk[reps, :] for Tk in lsTk]
    P = sparse(I, J, V, m, length(reps))
    return reduced, P
end

function _merge_proportional_cols_site_map(lsTk::Vector{<:SparseMatrixCSC{Tv, Int}}; tol::Float64 = 1e-12) where Tv
    n = size(lsTk[1], 2)
    norm2_blocks = [[_col_norm2(Tk, j) for j in 1:n] for Tk in lsTk]
    norm2 = [sum(n2[j] for n2 in norm2_blocks) for j in 1:n]
    skip = falses(n)
    reps = Int[]
    group = zeros(Int, n)
    coeff = zeros(Tv, n)
    for j in 1:n
        skip[j] && continue
        if norm2[j] <= tol^2
            skip[j] = true
            continue
        end
        push!(reps, j)
        g = length(reps)
        group[j] = g
        coeff[j] = one(Tv)
        skip[j] = true
        for k in (j + 1):n
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            c = _proportional_coeff_cols_site(lsTk, j, k, norm2_blocks, tol)
            c === nothing && continue
            group[k] = g
            coeff[k] = c
            skip[k] = true
        end
    end
    reduced = [isempty(reps) ? spzeros(Tv, size(Tk, 1), 0) : Tk[:, reps] for Tk in lsTk]
    return reduced, group, coeff, length(reps)
end

function _merge_proportional_cols_site(lsTk::Vector{<:SparseMatrixCSC{Tv, Int}}; tol::Float64 = 1e-12) where Tv
    n = size(lsTk[1], 2)
    norm2_blocks = [[_col_norm2(Tk, j) for j in 1:n] for Tk in lsTk]
    norm2 = [sum(n2[j] for n2 in norm2_blocks) for j in 1:n]
    skip = falses(n)
    reps = Int[]
    I = Int[]
    J = Int[]
    V = Tv[]
    for j in 1:n
        skip[j] && continue
        if norm2[j] <= tol^2
            skip[j] = true
            continue
        end
        push!(reps, j)
        g = length(reps)
        push!(I, g)
        push!(J, j)
        push!(V, one(Tv))
        for k in (j + 1):n
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            coeff = _proportional_coeff_cols_site(lsTk, j, k, norm2_blocks, tol)
            coeff === nothing && continue
            push!(I, g)
            push!(J, k)
            push!(V, coeff)
            skip[k] = true
        end
    end
    reduced = [isempty(reps) ? spzeros(Tv, size(Tk, 1), 0) : Tk[:, reps] for Tk in lsTk]
    Q = sparse(I, J, V, length(reps), n)
    return reduced, Q
end

function _merge_proportional_rows(T::SparseMatrixCSC{Tv, Int}; tol::Float64 = 1e-12) where Tv
    m, n = size(T)
    A = sparse(transpose(T))
    norm2 = [_col_norm2(A, j) for j in 1:m]
    skip = falses(m)
    reps = Int[]
    I = Int[]
    J = Int[]
    V = Tv[]
    for i in 1:m
        skip[i] && continue
        if norm2[i] <= tol^2
            skip[i] = true
            continue
        end
        push!(reps, i)
        g = length(reps)
        push!(I, i)
        push!(J, g)
        push!(V, one(Tv))
        for k in (i + 1):m
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            coeff = _proportional_coeff_cols(A, i, k, norm2[i], norm2[k], tol)
            coeff === nothing && continue
            push!(I, k)
            push!(J, g)
            push!(V, coeff)
            skip[k] = true
        end
    end
    Tred = isempty(reps) ? spzeros(Tv, 0, n) : T[reps, :]
    P = sparse(I, J, V, m, length(reps))
    return Tred, P
end

function _merge_proportional_cols(T::SparseMatrixCSC{Tv, Int}; tol::Float64 = 1e-12) where Tv
    m, n = size(T)
    norm2 = [_col_norm2(T, j) for j in 1:n]
    skip = falses(n)
    reps = Int[]
    I = Int[]
    J = Int[]
    V = Tv[]
    for j in 1:n
        skip[j] && continue
        if norm2[j] <= tol^2
            skip[j] = true
            continue
        end
        push!(reps, j)
        g = length(reps)
        push!(I, g)
        push!(J, j)
        push!(V, one(Tv))
        for k in (j + 1):n
            skip[k] && continue
            if norm2[k] <= tol^2
                skip[k] = true
                continue
            end
            coeff = _proportional_coeff_cols(T, j, k, norm2[j], norm2[k], tol)
            coeff === nothing && continue
            push!(I, g)
            push!(J, k)
            push!(V, coeff)
            skip[k] = true
        end
    end
    Tred = isempty(reps) ? spzeros(Tv, m, 0) : T[:, reps]
    Q = sparse(I, J, V, length(reps), n)
    return Tred, Q
end

function _remap_columns_sum(A::SparseMatrixCSC{Tv, Int}, group::Vector{Int}, coeff::Vector{Tv}, nnew::Int) where Tv
    m, n = size(A)
    n == length(group) || throw(DimensionMismatch("column map length does not match matrix width"))
    nnew == 0 && return spzeros(Tv, m, 0)
    nnzA = length(nonzeros(A))
    I = Vector{Int}(undef, nnzA)
    J = Vector{Int}(undef, nnzA)
    V = Vector{Tv}(undef, nnzA)
    ptr = 1
    rows = rowvals(A)
    vals = nonzeros(A)
    @inbounds for oldj in 1:n
        g = group[oldj]
        g == 0 && continue
        c = coeff[oldj]
        for p in nzrange(A, oldj)
            I[ptr] = rows[p]
            J[ptr] = g
            V[ptr] = vals[p] * c
            ptr += 1
        end
    end
    B = sparse(resize!(I, ptr - 1), resize!(J, ptr - 1), resize!(V, ptr - 1), m, nnew)
    dropzeros!(B)
    return B
end

function _remap_rows_sum(A::SparseMatrixCSC{Tv, Int}, group::Vector{Int}, coeff::Vector{Tv}, nnew::Int) where Tv
    m, n = size(A)
    m == length(group) || throw(DimensionMismatch("row map length does not match matrix height"))
    nnew == 0 && return spzeros(Tv, 0, n)
    nnzA = length(nonzeros(A))
    I = Vector{Int}(undef, nnzA)
    J = Vector{Int}(undef, nnzA)
    V = Vector{Tv}(undef, nnzA)
    ptr = 1
    rows = rowvals(A)
    vals = nonzeros(A)
    @inbounds for j in 1:n
        for p in nzrange(A, j)
            oldi = rows[p]
            g = group[oldi]
            g == 0 && continue
            I[ptr] = g
            J[ptr] = j
            V[ptr] = vals[p] * coeff[oldi]
            ptr += 1
        end
    end
    B = sparse(resize!(I, ptr - 1), resize!(J, ptr - 1), resize!(V, ptr - 1), nnew, n)
    dropzeros!(B)
    return B
end

function _write_sparse_mpo_from_sparse(lsT::Vector{<:Vector{<:SparseMatrixCSC}}, Tree::InteractionTree{L}; tol::Float64 = 1e-12) where L
    lsH = Vector{SparseMPOTensor}(undef, L)
    for si in 1:L
        Dl = size(lsT[si][1], 1)
        Dr = size(lsT[si][1], 2)
        H = SparseMPOTensor(nothing, Dl, Dr)
        for k in eachindex(lsT[si])
            Tk = lsT[si][k]
            rows = rowvals(Tk)
            vals = nonzeros(Tk)
            for j in 1:size(Tk, 2)
                for p in nzrange(Tk, j)
                    i = rows[p]
                    s = vals[p]
                    Op = deepcopy(Tree.Ops[si][k])
                    if abs(imag(s)) < tol
                        s = real(s)
                    end
                    Op.strength[] = s
                    H[i, j] += Op
                end
            end
        end
        lsH[si] = H
    end
    return SparseMPO(lsH)
end

function _to_dense3(lsT::Vector{<:Vector{<:SparseMatrixCSC}})
    L = length(lsT)
    FF = eltype(lsT[1][1])
    out = Vector{Array{FF, 3}}(undef, L)
    for si in 1:L
        Dl = size(lsT[si][1], 1)
        Dr = size(lsT[si][1], 2)
        nops = length(lsT[si])
        T = zeros(FF, Dl, nops, Dr)
        for k in 1:nops
            Tk = lsT[si][k]
            rows = rowvals(Tk)
            vals = nonzeros(Tk)
            for j in 1:Dr
                for p in nzrange(Tk, j)
                    T[rows[p], k, j] = vals[p]
                end
            end
        end
        out[si] = T
    end
    return out
end

function _write_sparse_mpo_from_dense(lsT::Vector{Array{FF, 3}}, Tree::InteractionTree{L}; tol::Float64 = 1e-12) where {FF, L}
    lsH = Vector{SparseMPOTensor}(undef, L)
    for si in 1:L
        sz = size(lsT[si])
        H = SparseMPOTensor(nothing, sz[1], sz[3])
        for i in 1:sz[1], j in 1:sz[3], k in 1:sz[2]
            iszero(lsT[si][i, k, j]) && continue
            Op = deepcopy(Tree.Ops[si][k])
            s = lsT[si][i, k, j]
            if abs(imag(s)) < tol
                s = real(s)
            end
            Op.strength[] = s
            H[i, j] += Op
        end
        lsH[si] = H
    end
    return SparseMPO(lsH)
end

end

"""
    OptimizedAutomataMPO(Tree::InteractionTree; compress::Int64 = 1, tol::Float64 = 1e-12) -> SparseMPO

Public interface for the optimized sparse automata MPO builder.
"""
function OptimizedAutomataMPO(Tree::InteractionTree{L}; compress::Int64 = 1, tol::Float64 = 1e-12) where L
    return OptimizedAutomataImpl.AutomataMPO(Tree; compress = compress, tol = tol)
end
