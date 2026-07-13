"""
Module with functions to reproduce some results of the paper: 

    " Eliminating enclosed voids in topology optimization using a linear PDE-constrained framework"

    The main function to be called is `reproduce`, defined at the end of this file, whose arguments are all optional
    with default values:
    
    domain_case=:fig4 (default), :fig5, :fig7, :fig10 specifies the domain case to be reproduced, see the paper for details.
    nc=nothing (default) specifies the number of cells in each direction, if nothing is provided, a default value is used for each domain_case.
    order=1 (default) specifies the order of the FE interpolation used.
    p=8 (default) is the exponent of the diffusion coefficient in the indicator function problem, eq. (6) of the paper.
    q=8 (default) is the exponent of the volume of the voids, eq. (13) of the paper.
    ε=1.0e-8 (default) is a small regularization parameter, eq. (6) of the paper.
    ε1=1.0   (default) is the anisotropy control parameter, eq. (5) of the paper.
    ε2=1.0e-8 (default) is a small regularization parameter, eq. (5) of the paper.
    β=4.0 (default) is the projection parameter, eq. (9) of the paper.
    pars=[4.0 10.0 10.0] (default) is a vector of parameters for the domain_case, see domain_spec function below
    r_coeff=3.0 (default) is the coefficient to compute the filter radius, rh = r_coeff * h, where h is the mesh size.
    write_vtk=true (default) specifies whether to write VTK files or not.
    vtk_prefix="test" (default) is the prefix for the VTK files.


"""
module EnclosedVoids
using Gridap
using Gridap.CellData
using SparseArrays

export reproduce

# Auxiliar functions to lump the mass matrix, see https://doi.org/10.1137/22M1488934
function lump!(A::AbstractArray{T,2}) where T
    for i in axes(A, 1)
        s = zero(T)
        for j in axes(A, 2)
            s += A[i, j]
            A[i, j] = zero(T)
        end
        A[i, i] = s
    end
end
function lump(a::DomainContribution)
    for array in values(a.dict)
        lazy_map(lump!,array)
    end
    return a
end

# Definition of the domain cases and their parameters
function unsupported_domain_case_error(domain_case::Symbol)
    error("Unsupported domain_case=$(domain_case). Use one of: :fig4, :fig5, :fig7, :fig10")
end

function default_nc(domain_case::Symbol)
    if domain_case == :fig7
        return (200, 150)
    elseif domain_case == :fig4 || domain_case == :fig5
        return (100, 100)
    elseif domain_case == :fig10
        return (200, 200)
    else
        unsupported_domain_case_error(domain_case)
    end
end

function domain_spec(domain_case::Symbol, pars=nothing)
    if domain_case in (:fig4, :fig10)
        @assert !isnothing(pars) "domain_case=$(domain_case) requires parameters, e.g. pars=[4.0, 10.0, 10.0]"
        p = pars
        L, H = 20.0, 20.0
        Ve = 4 * p[1]^2
        empty_region = x -> (((x[1] <= 2 || x[1] >= 18 || x[2] <= 2 || x[2] >= 18) ||
                              (abs(x[1] - p[2]) <= p[1] && abs(x[2] - p[3]) <= p[1])) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    elseif domain_case == :fig5
        @assert !isnothing(pars) "domain_case=$(domain_case) requires parameters, e.g. pars=[4.0, 10.0, 10.0]"
        p = pars
        L, H = 20.0, 20.0
        Ve = π * p[1]^2
        empty_region = x -> (((x[1] <= 2 || x[1] >= 18 || x[2] <= 2 || x[2] >= 18) ||
                              ((x[1] - p[2])^2 + (x[2] - p[3])^2 <= p[1]^2)) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    elseif domain_case == :fig7
        L, H = 20.0, 15.0
        Ve = 0.0
        empty_region = x -> (((1 <= x[1] <= 3 && x[2] <= 14) ||
                            (3 <= x[1] <= 5 && 12 <= x[2] <= 14) ||
                            (5 <= x[1] <= 6 && 7 <= x[2] <= 14) ||
                            (4 <= x[1] <= 5 && 7 <= x[2] <= 11) ||
                            (6 <= x[1] <= 19 && 7 <= x[2] <= 10)) ? 0.0 : 1.0)
        return (L=L, H=H, Ve=Ve, empty_region=empty_region)
    else
        unsupported_domain_case_error(domain_case)
    end
end

function set_tag_empty(model, empty_region::Function)
    function is_empty(coords)
        n = length(coords)
        x = (1 / n) * sum(coords)
        empty_region(x) == 0.0
    end

    labels = get_face_labeling(model)
    cell_entity = labels.d_to_dface_to_entity[end]
    empty_ = maximum(cell_entity) + 1
    solid_ = empty_ + 1

    grid = get_grid(model)
    cell_to_coords = get_cell_coordinates(grid)
    cell_to_is_empty = lazy_map(is_empty, cell_to_coords)
    cell_to_is_solid = lazy_map(!, cell_to_is_empty)
    empty = num_entities(labels) + 1
    solid = empty + 1
    cell_entity[Gridap.Arrays.collect1d(cell_to_is_empty)] .= empty
    cell_entity[Gridap.Arrays.collect1d(cell_to_is_solid)] .= solid
    add_tag!(labels, "empty", [empty])
    add_tag!(labels, "solid", [solid])

    return empty_, solid_
end

# Density function and its approximation (piecewise constant)
function set_density(model, Ω, empty_, solid_)
    function entity_to_ρ(entity)
        if entity == empty_
            ρ = 0.0
        elseif entity == solid_
            ρ = 1.0
        else
            ρ = -1.0
        end
        return ρ
    end

    ρ_reffe = ReferenceFE(lagrangian, Float64, 0)
    Q = TestFESpace(Ω, ρ_reffe, vector_type=Vector{Float64})
    P = Q
    labels = get_face_labeling(model)
    cell_entity = labels.d_to_dface_to_entity[end]
    ρ_dofs = map(entity_to_ρ, cell_entity)
    ρ_h = FEFunction(P, ρ_dofs)

    return ρ_h
end

function design_spaces(Ω)
    ρ_reffe = ReferenceFE(lagrangian, Float64, 0)
    P = TestFESpace(Ω, ρ_reffe, vector_type=Vector{Float64})

    ρf_reffe = ReferenceFE(lagrangian, Float64, 1)
    Qf = TestFESpace(Ω, ρf_reffe, vector_type=Vector{Float64})
    Pf = Qf
    return P, Pf, Qf
end

# PDE-based density filter see http://dx.doi.org/10.1002/nme.3072
struct Filter
    dΩ
    assem
    P
    Pf
    Qf
    ns
end

function (F::Filter)(ρ::AbstractVector{<:Real})
    ρh = FEFunction(F.P, ρ)
    b = assemble_vector(v -> ∫(v * ρh)F.dΩ, F.assem, F.Qf)
    ρfh = zero(F.Pf)
    x = get_free_dof_values(ρfh)
    solve!(x, F.ns, b)
    return x
end

function (F::Filter)(ρ_h)
    b = assemble_vector(v -> ∫(v * ρ_h)F.dΩ, F.assem, F.Qf)
    ρfh = zero(F.Pf)
    x = get_free_dof_values(ρfh)
    solve!(x, F.ns, b)
    xh = FEFunction(F.Pf, x)
    return xh
end

get_algebraic_operator(F::Filter) = F.ns

# Indicator function and its adjoint, section 3 of the paper
function set_indicator_function_spaces(Ω, ρh)
    φ_reffe = ReferenceFE(lagrangian, Float64, 1)
    Vφ = TestFESpace(Ω, φ_reffe, dirichlet_tags="boundary")
    dirichlet_values = get_free_dof_values(ρh)[Vφ.metadata.dirichlet_dof_to_node]
    Uφ = TrialFESpace(dirichlet_values, Vφ)
    return Vφ, Uφ
end

function set_adjoint_spaces(Ω)
    λφ_reffe = ReferenceFE(lagrangian, Float64, 1)
    Vλφ = TestFESpace(Ω, λφ_reffe, dirichlet_tags="boundary")
    Uλφ = TrialFESpace(Vλφ,0.0)
    return Vλφ, Uλφ
end

function indicator_function(Vφ, Uφ, dΩ, ρh, p::Int, ε::Float64, ε1::Float64, ε2::Float64)
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    m(ρ) = ρ^p
    f(ρ) = m(ρ)

    aᵥ(φ,ψ) = ∫(
        k ∘ (ρh) * (∇(ψ) ⋅ ∇(φ)) -
        k ∘ (ρh) * (1 - ε1) * (∇(ρh) ⋅ ∇(ψ)) ⋅ (∇(ρh) ⋅ ∇(φ)) / (ε2 + ∇(ρh) ⋅ ∇(ρh))
    )dΩ + lump(∫((m ∘ (ρh)) * (ψ * φ))dΩ)

    lᵥ(ψ) = ∫(ψ * (f ∘ (ρh))) * dΩ

    op = AffineFEOperator(aᵥ, lᵥ, Uφ, Vφ)
    φh = solve(op)
    return φh
end

# Here the adjoint variable λφ corresponds to \phi in the paper. We use this symbol because \phi and 
# \varphi are not distinguishable in some editors. Note that the operator is self-adjoint, but
# boundary conditions (included in the space Uλφ) are different from those of φ (included in Uφ).
function adjoint(Vλφ, Uλφ, dΩ, ρh, p::Int, q::Int, ε::Float64, ε1::Float64, ε2::Float64)
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    m(ρ) = ρ^p
    dF(ρ) = (-1) * q * (1 - ρ)^(q - 1)

    aᵥ(λφ, ψ) = ∫(
        k ∘ (ρh) * (∇(ψ) ⋅ ∇(λφ)) -
        k ∘ (ρh) * (1 - ε1) * (∇(ρh) ⋅ ∇(ψ)) ⋅ (∇(ρh) ⋅ ∇(λφ)) / (ε2 + ∇(ρh) ⋅ ∇(ρh))
    )dΩ + lump(∫((m ∘ (ρh)) * (ψ * λφ))dΩ)

    lᵥ(ψ) = ∫(ψ * (dF ∘ (ρh))) * dΩ

    op = AffineFEOperator(aᵥ, lᵥ, Uλφ, Vλφ)
    λφ = solve(op)
    return λφ
end

function sensitivity(P, Pf, Vλφ, Uλφ, ρh, ρth, dρth, φh, Ω, dΩ, Γ, dΓ, F, p::Int, q::Int, ε::Float64, ε1::Float64, ε2::Float64; write_vtk=false, vtk_prefix="test_sensitivity")
    k(ρ) = (1 - ε) * (1.0 - ρ)^p + ε
    dk(ρ) = -p * (1 - ε) * (1.0 - ρ)^(p - 1)
    m(ρ) = ρ^p
    dm(ρ) = p * ρ^(p - 1)
    dF(ρ) = (-1) * q * (1 - ρ)^(q - 1)

    λφ = adjoint(Vλφ, Uλφ, dΩ, ρh, p, q, ε, ε1, ε2)

    l1(v) = ∫(dF ∘ (ρth) * φh * v)dΩ
    l1_v = assemble_vector(l1, Pf)
    wv1 = similar(l1_v)
    solve!(wv1, get_algebraic_operator(F), l1_v)
    wh1 = FEFunction(Pf, wv1)
    term1(δρ) = ∫(wh1 * δρ)dΩ

    l2(v) = ∫(dk ∘ (ρth) * (∇(φh) ⋅ ∇(λφ)) * v * dρth)dΩ
    l2_v = assemble_vector(l2, Pf)
    wv2 = similar(l2_v)
    solve!(wv2, get_algebraic_operator(F), l2_v)
    wh2 = FEFunction(Pf, wv2)
    term2(δρ) = ∫(wh2 * δρ)dΩ

    l3(v) = ∫(dm ∘ (ρth) * φh * λφ * v * dρth)dΩ
    l3_v = assemble_vector(l3, Pf)
    wv3 = similar(l3_v)
    solve!(wv3, get_algebraic_operator(F), l3_v)
    wh3 = FEFunction(Pf, wv3)
    term3(δρ) = ∫(wh3 * δρ)dΩ

    l4(v) = ∫(dm ∘ (ρth) * λφ * v * dρth)dΩ
    l4_v = assemble_vector(l4, Pf)
    wv4 = similar(l4_v)
    solve!(wv4, get_algebraic_operator(F), l4_v)
    wh4 = FEFunction(Pf, wv4)
    term4(δρ) = ∫((-1) * wh4 * δρ)dΩ

    n = get_normal_vector(Γ)
    l5(v) = ∫((∇(λφ) ⋅ n) * v * dρth)dΓ
    l5_v = assemble_vector(l5, Pf)
    wv5 = similar(l5_v)
    solve!(wv5, get_algebraic_operator(F), l5_v)
    wh5 = FEFunction(Pf, wv5)
    term5(δρ) = ∫((-1) * wh5 * δρ)dΩ

    term1_v = assemble_vector(term1, P)
    term2_v = assemble_vector(term2, P)
    term3_v = assemble_vector(term3, P)
    term4_v = assemble_vector(term4, P)
    term5_v = assemble_vector(term5, P)
    DVδρ(δρ) = term1(δρ) + term2(δρ) + term3(δρ) + term4(δρ) + term5(δρ)
    DVδρ_v = assemble_vector(DVδρ, P)

    if write_vtk
        writevtk(
            Ω,
            vtk_prefix * "_sensitivity",
            cellfields=[
                "DVδρ" => FEFunction(P, DVδρ_v),
                "term1" => FEFunction(P, term1_v),
                "term2" => FEFunction(P, term2_v),
                "term3" => FEFunction(P, term3_v),
                "term4" => FEFunction(P, term4_v),
                "term5" => FEFunction(P, term5_v),
            ]
        )
    end

    return DVδρ_v
end

function reproduce(; domain_case=:fig4, nc=nothing, order=1, p=8, q=8, ε=1.0e-8, ε1=1.0, ε2=1.0e-8, β=4.0, pars=[4.0 10.0 10.0], r_coeff=0.5, write_vtk=true, vtk_prefix="test")
    nc_eff = isnothing(nc) ? default_nc(domain_case) : nc
    spec = domain_spec(domain_case, pars)
    L, H, Ve = spec.L, spec.H, spec.Ve
    h = L / nc_eff[1]
    domain = (0, L, 0, H)

    model = CartesianDiscreteModel(domain, nc_eff)
    Ω = Interior(model)
    dΩ = Measure(Ω, 2 * order)
    Γ = BoundaryTriangulation(model)
    dΓ = Measure(Γ, 2 * order)

    empty_, solid_ = set_tag_empty(model, spec.empty_region)
    P, Pf, Qf = design_spaces(Ω)
    ρh = set_density(model, Ω, empty_, solid_)

    rh = r_coeff * h
    af(u, v) = ∫(((rh)^2) * (∇(v) ⋅ ∇(u)) + (v * u))dΩ
    Tm = SparseMatrixCSC{Float64, Int64}
    Tv = Vector{Float64}
    assem = SparseMatrixAssembler(Tm, Tv, Pf, Qf)
    Kf = assemble_matrix(af, assem, Pf, Qf)
    nsKf = numerical_setup(symbolic_setup(LUSolver(), Kf), Kf)
    F = Filter(dΩ, assem, P, Pf, Qf, nsKf)

    ρfh = F(ρh)
    ρf = get_free_dof_values(ρfh)

    η = 0.5
    T(ρ) = (tanh(β * η) + tanh(β * (ρ - η))) / (tanh(β * η) + tanh(β * (1.0 - η)))
    dT(ρ) = β * (1.0 - tanh(β * (ρ - η))^2) / (tanh(β * η) + tanh(β * (1.0 - η)))

    ρt = T.(ρf)
    ρth = FEFunction(Pf, ρt)
    dρth = (ρ -> dT(ρ)) ∘ ρfh

    Vφ, Uφ = set_indicator_function_spaces(Ω, ρth)

    φh = indicator_function(Vφ, Uφ, dΩ, ρth, p, ε, ε1, ε2)
    g(ρ) = (1 - ρ)^q
    Vh = sum(∫((g ∘ (ρth)) * φh)dΩ)

    DVδρ_v = nothing

    if write_vtk
        if domain_case == :fig10
            Vλφ, Uλφ = set_adjoint_spaces(Ω)
            DVδρ_v = sensitivity(
                P, Pf, Vλφ, Uλφ, ρh, ρth, dρth, φh, Ω, dΩ, Γ, dΓ, F,
                p, q, ε, ε1, ε2;
                write_vtk=true,
                vtk_prefix=vtk_prefix
            )
        else
            vtk_fields = Any[
                "ρh" => ρh,
                "ρth" => ρth,
                "grad(ρth)" => ∇(ρth),
                "φh" => φh,
                "Vev" => ((g ∘ (ρth)) * φh),
            ]

            writevtk(
                Ω,
                vtk_prefix,
                cellfields=vtk_fields
            )
        end
    end

    println("=== Enclosed voids reproducer finished ===")
    println("nc = ", nc_eff)
    println("Vh = ", Vh)
    println("domain_case = ", domain_case)
    println("Ve(analytical) = ", Ve)
    println("Vh/Ve = ", Vh / Ve)
    if write_vtk
        println("vtk prefix = ", vtk_prefix)
    end
    return Vh, Ve, DVδρ_v
end

"""
Run the demo with: 

julia --project=. -e 'include("scripts/demo_phi_sensitivity.jl"); run_demo(domain_case=:fig4, nc=(100,100), pars=[4.0, 10.0, 10.0], vtk_prefix="demo_phi_sensitivity_fig4")'

julia --project=. -e 'include("scripts/demo_phi_sensitivity.jl"); run_demo(domain_case=:fig5, nc=(100,100), pars=[4.0, 10.0, 10.0], vtk_prefix="demo_phi_sensitivity_fig5")'

julia --project=. -e 'include("scripts/demo_phi_sensitivity.jl"); run_demo(domain_case=:fig7, nc=(100,75), vtk_prefix="demo_phi_sensitivity_fig7")'

julia --project=. -e 'include("scripts/demo_phi_sensitivity.jl"); run_demo(domain_case=:fig10, nc=(200,200), pars=[4.0, 10.0, 10.0], r_coeff=3.0, vtk_prefix="demo_phi_sensitivity_fig10")'

"""

end