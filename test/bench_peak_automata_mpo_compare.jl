using FiniteMPS
using LinearAlgebra
using Random

module OptimizedAutomataCurrent
using FiniteMPS
const OptimizedAutomataMPO = FiniteMPS.OptimizedAutomataMPO
const OptimizedAutomataImpl = FiniteMPS.OptimizedAutomataImpl
end

module OptimizedAutomataPrevious
using FiniteMPS
const OptimizedAutomataMPO = FiniteMPS.OptimizedAutomataMPO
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

function build_case(case::String)
    Random.seed!(1234)

    if case == "spinless_real_half_c1_L20"
        L = 20
        T = rand(L, L)
        T += T'
        return build_spinless_tree(T; half_only = true), 1
    elseif case == "spinless_real_half_c1_L100"
        L = 100
        T = rand(L, L)
        T += T'
        return build_spinless_tree(T; half_only = true), 1
    elseif case == "spinless_complex_full_c1_L16"
        L = 16
        T = rand(ComplexF64, L, L)
        T += T'
        return build_spinless_tree(T; half_only = false), 1
    elseif case == "su2_spin_c1_L20"
        L = 20
        J = rand(L, L)
        J += J'
        return build_su2_spin_tree(J), 1
    elseif case == "su2_spin_c0_L20"
        L = 20
        J = rand(L, L)
        J += J'
        return build_su2_spin_tree(J), 0
    else
        error("unknown case: $case")
    end
end

function run_case(case::String, version::String)
    Tree, compress = build_case(case)
    GC.gc()
    t0 = time()
    H = if version == "previous"
        OptimizedAutomataPrevious.OptimizedAutomataMPO(deepcopy(Tree); compress = compress)
    elseif version == "original"
        FiniteMPS.AutomataMPO(deepcopy(Tree); compress = compress)
    elseif version == "current"
        OptimizedAutomataCurrent.OptimizedAutomataMPO(deepcopy(Tree); compress = compress)
    else
        error("unknown version: $version")
    end
    elapsed = time() - t0

    println("case=$(case)")
    println("version=$(version)")
    println("compress=$(compress)")
    println("elapsed_s=$(elapsed)")
    println("result_bytes=$(Base.summarysize(H))")
end

run_case(ARGS[1], ARGS[2])
