using Test
using FiniteMPS
using LinearAlgebra: issymmetric
import FiniteMPS.SparseArrays: sparse

module OptimizedAutomataReference
using FiniteMPS
const OptimizedAutomataMPO = FiniteMPS.OptimizedAutomataMPO
const OptimizedAutomataImpl = FiniteMPS.OptimizedAutomataImpl
end

function _build_spinless_tree(Tij::AbstractMatrix{T}; half_only::Bool) where {T <: Number}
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

function _build_su2_spin_tree(Jij::AbstractMatrix{T}) where {T <: Number}
    @assert issymmetric(Jij)
    L = size(Jij, 1)
    Tree = InteractionTree(L)

    for i in 1:L, j in (i + 1):L
        addIntr!(Tree, SU2Spin.SS, (i, j), (false, false), Jij[i, j];
            pspace = SU2Spin.pspace, name = (:SL, :SR))
    end

    return Tree
end

function _test_same_operator(lhs, rhs; atol::Float64 = 1e-12)
    @test typeof(lhs) === typeof(rhs)
    @test lhs == rhs
    @test lhs.strength[] ≈ rhs.strength[] atol = atol rtol = atol
end

function _test_same_sparse_mpo(lhs::SparseMPO, rhs::SparseMPO; atol::Float64 = 1e-12)
    @test length(lhs.A) == length(rhs.A)

    for si in eachindex(lhs.A)
        HA = lhs.A[si]
        HB = rhs.A[si]
        @test size(HA) == size(HB)

        for idx in eachindex(HA)
            OA = HA[idx]
            OB = HB[idx]

            if isnothing(OA) || isnothing(OB)
                @test isnothing(OA) == isnothing(OB)
            else
                _test_same_operator(OA, OB; atol = atol)
            end
        end
    end
end

function _test_same_sparse_matrix(lhs, rhs; atol::Float64 = 1e-12)
    @test size(lhs) == size(rhs)
    @test Matrix(lhs) ≈ Matrix(rhs) atol = atol rtol = atol
end

function _test_same_supermps_sparse(Tree; atol::Float64 = 1e-12)
    denseT, denseS = FiniteMPS._superMPS(deepcopy(Tree))
    sparseT, sparseS = OptimizedAutomataReference.OptimizedAutomataImpl._superMPS_sparse(deepcopy(Tree))

    @test length(denseT) == length(sparseT)
    @test length(denseS) == length(sparseS)

    for si in eachindex(denseS)
        _test_same_sparse_matrix(sparseS[si], denseS[si]; atol = atol)
    end

    for si in eachindex(denseT)
        @test length(sparseT[si]) == size(denseT[si], 2)
        for k in eachindex(sparseT[si])
            _test_same_sparse_matrix(sparseT[si][k], denseT[si][:, k, :]; atol = atol)
        end
    end
end

@testset "optimized automata mpo" verbose = true begin
    @testset "compress=1 matches original for real coefficients" begin
        L = 4
        Tij = rand(L, L)
        Tij += Tij'
        Tree = _build_spinless_tree(Tij; half_only = true)

        H_original = FiniteMPS.AutomataMPO(deepcopy(Tree); compress = 1)
        H_optimized = OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = 1)

        _test_same_sparse_mpo(H_original, H_optimized)
    end

    @testset "compress=1 matches original for complex coefficients" begin
        L = 4
        Tij = rand(ComplexF64, L, L)
        Tij += Tij'
        Tree = _build_spinless_tree(Tij; half_only = false)

        H_original = FiniteMPS.AutomataMPO(deepcopy(Tree); compress = 1)
        H_optimized = OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = 1)

        _test_same_sparse_mpo(H_original, H_optimized)
    end

    @testset "compress=0 smoke test matches original" begin
        L = 4
        Tij = rand(L, L)
        Tij += Tij'
        Tree = _build_spinless_tree(Tij; half_only = true)

        H_original = FiniteMPS.AutomataMPO(deepcopy(Tree); compress = 0)
        H_optimized = OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = 0)

        _test_same_sparse_mpo(H_original, H_optimized)
    end

    @testset "_superMPS_sparse matches dense reference" begin
        Tij = rand(ComplexF64, 5, 5)
        Tij += Tij'
        _test_same_supermps_sparse(_build_spinless_tree(Tij; half_only = false))

        Jij = rand(5, 5)
        Jij += Jij'
        _test_same_supermps_sparse(_build_su2_spin_tree(Jij))
    end

    @testset "SU2 spin compress=1 matches original" begin
        L = 4
        Jij = rand(L, L)
        Jij += Jij'
        Tree = _build_su2_spin_tree(Jij)

        H_original = FiniteMPS.AutomataMPO(deepcopy(Tree); compress = 1)
        H_optimized = OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = 1)

        _test_same_sparse_mpo(H_original, H_optimized)
    end

    @testset "SU2 spin compress=0 matches original" begin
        L = 4
        Jij = rand(L, L)
        Jij += Jij'
        Tree = _build_su2_spin_tree(Jij)

        H_original = FiniteMPS.AutomataMPO(deepcopy(Tree); compress = 0)
        H_optimized = OptimizedAutomataReference.OptimizedAutomataMPO(deepcopy(Tree); compress = 0)

        _test_same_sparse_mpo(H_original, H_optimized)
    end

    @testset "sitewise compress helpers match hcat/vcat reference" begin
        site = [
            sparse([1, 2, 3], [1, 2, 3], [1.0, 2.0, 3.0], 4, 4),
            sparse([1, 2, 3], [1, 2, 3], [2.0, 4.0, 6.0], 4, 4),
            sparse([1, 4], [2, 4], [1.5, -0.5], 4, 4),
        ]

        Tred_ref, P_ref = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_rows(
            OptimizedAutomataReference.OptimizedAutomataImpl._site_hcat(site);
            tol = 1e-12,
        )
        rows_site, P_site = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_rows_site(
            deepcopy(site);
            tol = 1e-12,
        )

        @test length(rows_site) == length(site)
        for (lhs, rhs) in zip(rows_site, OptimizedAutomataReference.OptimizedAutomataImpl._split_hcat(Tred_ref, length(site), size(site[1], 2)))
            _test_same_sparse_matrix(lhs, rhs)
        end
        _test_same_sparse_matrix(P_site, P_ref)

        Tred_ref, Q_ref = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_cols(
            OptimizedAutomataReference.OptimizedAutomataImpl._site_vcat(site);
            tol = 1e-12,
        )
        cols_site, Q_site = OptimizedAutomataReference.OptimizedAutomataImpl._merge_proportional_cols_site(
            deepcopy(site);
            tol = 1e-12,
        )

        @test length(cols_site) == length(site)
        for (lhs, rhs) in zip(cols_site, OptimizedAutomataReference.OptimizedAutomataImpl._split_vcat(Tred_ref, size(site[1], 1), length(site)))
            _test_same_sparse_matrix(lhs, rhs)
        end
        _test_same_sparse_matrix(Q_site, Q_ref)
    end

    @testset "remap kernels match explicit P/Q multiplication" begin
        A = sparse([1, 2, 3, 1], [1, 2, 3, 4], [1.0, 2.0, -1.0, 0.5], 3, 4)
        group_col = [1, 1, 0, 2]
        coeff_col = [1.0, 2.0, 0.0, -0.5]
        P = sparse([1, 2, 4], [1, 1, 2], [1.0, 2.0, -0.5], 4, 2)
        _test_same_sparse_matrix(
            OptimizedAutomataReference.OptimizedAutomataImpl._remap_columns_sum(A, group_col, coeff_col, 2),
            A * P,
        )

        B = sparse([1, 2, 4, 3], [1, 2, 2, 3], [1.0, 2.0, -1.0, 0.25], 4, 3)
        group_row = [1, 0, 2, 1]
        coeff_row = [1.0, 0.0, -2.0, 0.5]
        Q = sparse([1, 2, 1], [1, 3, 4], [1.0, -2.0, 0.5], 2, 4)
        _test_same_sparse_matrix(
            OptimizedAutomataReference.OptimizedAutomataImpl._remap_rows_sum(B, group_row, coeff_row, 2),
            Q * B,
        )
    end

end
