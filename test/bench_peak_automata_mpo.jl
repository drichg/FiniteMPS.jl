using FiniteMPS
using LinearAlgebra
using Random

module OptimizedAutomataReference
using FiniteMPS
const OptimizedAutomataMPO = FiniteMPS.OptimizedAutomataMPO
const OptimizedAutomataImpl = FiniteMPS.OptimizedAutomataImpl
end

function build_spinless_tree(Tij::AbstractMatrix{T}; half_only::Bool) where {T <: Number}
    @assert ishermitian(Tij)
    L = size(Tij, 1)
    Tree = InteractionTree(L)

    if half_only
        for i in 1:L, j in (i + 1):L
            addIntr!(Tree, U1SpinlessFermion.FdagF, (i, j), (true, true),
                -Tij[i, j]; Z = U1SpinlessFermion.Z, name = (:Fdag, :F))
            addIntr!(Tree, U1SpinlessFermion.FFdag, (i, j), (true, true),
                Tij[i, j]'; Z = U1SpinlessFermion.Z, name = (:F, :Fdag))
        end
    else
        for i in 1:L, j in 1:L
            i == j && continue
            addIntr!(Tree, U1SpinlessFermion.FdagF, (i, j), (true, true),
                -Tij[i, j]; Z = U1SpinlessFermion.Z, name = (:Fdag, :F))
        end
    end

    for i in 1:L
        addIntr!(Tree, U1SpinlessFermion.n, i, -Tij[i, i]; name = :n)
    end

    return Tree
end

function build_su2_spin_tree(Jij::AbstractMatrix{T}) where {T <: Number}
    @assert issymmetric(Jij)
    L = size(Jij, 1)
    Tree = InteractionTree(L)

    for i in 1:L, j in (i + 1):L
        addIntr!(Tree, SU2Spin.SS, (i, j), (false, false), Jij[i, j];
            pspace = SU2Spin.pspace, name = (:SL, :SR))
    end

    return Tree
end

function run_case(case::String, version::String)
    Random.seed!(1234)

    if case == "spinless_real_half_c1_L20"
        L = 20
        T = rand(L, L)
        T += T'
        Tree = build_spinless_tree(T; half_only = true)
        compress = 1
    elseif case == "spinless_complex_full_c1_L16"
        L = 16
        T = rand(ComplexF64, L, L)
        T += T'
        Tree = build_spinless_tree(T; half_only = false)
        compress = 1
    elseif case == "su2_spin_c1_L20"
        L = 20
        J = rand(L, L)
        J += J'
        Tree = build_su2_spin_tree(J)
        compress = 1
    elseif case == "su2_spin_c0_L20"
        L = 20
        J = rand(L, L)
        J += J'
        Tree = build_su2_spin_tree(J)
        compress = 0
    else
        error("unknown case: $case")
    end

    GC.gc()
    t0 = time()
    H = if version == "original"
        FiniteMPS.AutomataMPO(deepcopy(Tree); compress = compress)
    elseif version == "optimized"
        OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = compress)
    else
        error("unknown version: $version")
    end
    elapsed = time() - t0

    println("case=$(case)")
    println("version=$(version)")
    println("elapsed_s=$(elapsed)")
    println("result_bytes=$(Base.summarysize(H))")
end

function run_case_stages(case::String)
    Random.seed!(1234)

    if case == "spinless_real_half_c1_L20"
        L = 20
        T = rand(L, L)
        T += T'
        Tree = build_spinless_tree(T; half_only = true)
        compress = 1
    elseif case == "spinless_complex_full_c1_L16"
        L = 16
        T = rand(ComplexF64, L, L)
        T += T'
        Tree = build_spinless_tree(T; half_only = false)
        compress = 1
    elseif case == "su2_spin_c1_L20"
        L = 20
        J = rand(L, L)
        J += J'
        Tree = build_su2_spin_tree(J)
        compress = 1
    elseif case == "su2_spin_c0_L20"
        L = 20
        J = rand(L, L)
        J += J'
        Tree = build_su2_spin_tree(J)
        compress = 0
    else
        error("unknown case: $case")
    end

    function print_stage(name, rslt, payload)
        println("stage=$(name)")
        println("  time_s=$(rslt.time)")
        println("  alloc_bytes=$(rslt.bytes)")
        println("  payload_bytes=$(Base.summarysize(payload))")
    end

    function clone_site_tensors(lsT)
        return [copy(site) for site in lsT]
    end

    GC.gc()
    tree_stage = deepcopy(Tree)
    rslt = @timed OptimizedAutomataReference.OptimizedAutomataImpl._superMPS_sparse(tree_stage)
    lsT, lsS = rslt.value
    print_stage("_superMPS_sparse", rslt, (lsT, lsS))

    rslt = @timed OptimizedAutomataReference.OptimizedAutomataImpl._compress0_sparse!(lsT, lsS)
    lsT = rslt.value
    print_stage("_compress0_sparse!", rslt, lsT)

    if compress == 1
        L = length(lsT)

        rslt = @timed begin
            tmp = clone_site_tensors(lsT)
            for si in reverse(2:L)
                tmp[si], group, coeff, nnew = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_rows_site_map(tmp[si])
                for k in eachindex(tmp[si - 1])
                    tmp[si - 1][k] = OptimizedAutomataReference.OptimizedAutomataImpl._remap_columns_sum(tmp[si - 1][k], group, coeff, nnew)
                end
            end
            tmp
        end
        print_stage("_compress1_rows_sweep", rslt, rslt.value)

        rslt = @timed begin
            tmp = clone_site_tensors(lsT)
            for si in 1:(L - 1)
                tmp[si], group, coeff, nnew = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_cols_site_map(tmp[si])
                for k in eachindex(tmp[si + 1])
                    tmp[si + 1][k] = OptimizedAutomataReference.OptimizedAutomataImpl._remap_rows_sum(tmp[si + 1][k], group, coeff, nnew)
                end
            end
            tmp
        end
        print_stage("_compress1_cols_sweep", rslt, rslt.value)

        rslt = @timed OptimizedAutomataReference.OptimizedAutomataImpl._compress1_sparse!(lsT)
        lsT = rslt.value
        print_stage("_compress1_sparse!", rslt, lsT)
    end

    rslt = @timed OptimizedAutomataReference.OptimizedAutomataImpl._write_sparse_mpo_from_sparse(lsT, Tree)
    H = rslt.value
    print_stage("_write_sparse_mpo_from_sparse", rslt, H)

    println("case=$(case)")
    println("compress=$(compress)")
    println("result_bytes=$(Base.summarysize(H))")
end

if length(ARGS) >= 3 && ARGS[3] == "stages"
    run_case_stages(ARGS[1])
else
    run_case(ARGS[1], ARGS[2])
end
