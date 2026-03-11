module LangmuirBenchmark

using Oceananigans
using Oceananigans.Units: minute, minutes, hours
using CUDA
using CairoMakie
using Printf
using Random

const GRID_SIZES = [(32, 32, 16), (64, 64, 32), (128, 128, 64), (256, 256, 128)]
const N_STEPS   = 10
const Δt_bench  = 10.0  # seconds

const g_bench              = Oceananigans.defaults.gravitational_acceleration
const amplitude_bench      = 0.8
const wavelength_bench     = 60.0
const wavenumber_bench     = 2π / wavelength_bench
const frequency_bench      = sqrt(g_bench * wavenumber_bench)
const vertical_scale_bench = wavelength_bench / 4π
const Uˢ_bench             = amplitude_bench^2 * wavenumber_bench * frequency_bench

∂z_uˢ_bench(z, t) = (1 / vertical_scale_bench) * Uˢ_bench * exp(z / vertical_scale_bench)

const τx_bench = -3.72e-5  # m² s⁻²
const Jᵇ_bench =  2.307e-8 # m² s⁻³
const N²_bench =  1.936e-5 # s⁻²

function build_langmuir_model(arch, Nx, Ny, Nz)
    grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(128, 128, 64))

    u_bcs = FieldBoundaryConditions(top    = FluxBoundaryCondition(τx_bench))
    b_bcs = FieldBoundaryConditions(top    = FluxBoundaryCondition(Jᵇ_bench),
                                    bottom = GradientBoundaryCondition(N²_bench))

    model = NonhydrostaticModel(
        grid;
        coriolis            = FPlane(f=1e-4),
        advection           = WENO(order=9),
        tracers             = :b,
        buoyancy            = BuoyancyTracer(),
        stokes_drift        = UniformStokesDrift(∂z_uˢ=∂z_uˢ_bench),
        boundary_conditions = (u=u_bcs, b=b_bcs),
    )

    Random.seed!(1337)
    u★ = sqrt(abs(τx_bench))
    Ξ(z) = randn() * exp(z / 4)
    initial_mixed_layer_depth = 33
    stratification(z) = z < -initial_mixed_layer_depth ? N²_bench * z : N²_bench * (-initial_mixed_layer_depth)

    set!(model,
         u = (x, y, z) -> u★ * 1e-1 * Ξ(z),
         w = (x, y, z) -> u★ * 1e-1 * Ξ(z),
         b = (x, y, z) -> stratification(z) + 1e-1 * Ξ(z) * N²_bench * model.grid.Lz)

    return model
end

function benchmark_langmuir(arch, Nx, Ny, Nz)
    @info "Benchmarking $(arch isa GPU ? "GPU" : "CPU")  grid=($Nx×$Ny×$Nz)"

    model = build_langmuir_model(arch, Nx, Ny, Nz)

    time_step!(model, Δt_bench) # warm-up

    t_start = time()
    for _ in 1:N_STEPS
        time_step!(model, Δt_bench)
    end
    arch isa GPU && CUDA.synchronize()

    elapsed = time() - t_start
    @info @sprintf("  → %.4f s per step\n", elapsed / N_STEPS)
    return elapsed / N_STEPS
end

cpu_times     = Float64[]
gpu_times     = Float64[]
gpu_available = CUDA.functional()
labels        = ["$(s[1])³" for s in GRID_SIZES]

for (Nx, Ny, Nz) in GRID_SIZES
    push!(cpu_times, benchmark_langmuir(CPU(), Nx, Ny, Nz))
    gpu_available && push!(gpu_times, benchmark_langmuir(GPU(), Nx, Ny, Nz))
end

# Plot

bg      = RGBf(0.06, 0.06, 0.10)
panel   = RGBf(0.10, 0.10, 0.16)
cpu_col = RGBf(0.33, 0.75, 0.93)
gpu_col = RGBf(0.13, 0.85, 0.53)
acc_col = RGBf(1.00, 0.82, 0.18)

fig = Figure(size=(1100, 700), backgroundcolor=bg, figure_padding=(40, 40, 30, 30))

Label(fig[0, 1:2],
      "CPU vs GPU: Langmuir Turbulence Simulation ($N_STEPS Steps)",
      fontsize=20, font=:bold, color=:white, halign=:center, tellwidth=false)

ax1 = Axis(fig[1, 1];
           backgroundcolor=panel, title="Wall-clock Time per Step",
           titlefont=:bold, titlecolor=:white,
           xlabel="Grid size", ylabel="Time (seconds)",
           xlabelcolor=RGBAf(1,1,1,0.7), ylabelcolor=RGBAf(1,1,1,0.7),
           xticklabelcolor=:white, yticklabelcolor=:white,
           xgridcolor=RGBAf(1,1,1,0.07), ygridcolor=RGBAf(1,1,1,0.07),
           xticks=(1:length(labels), labels),
           bottomspinecolor=RGBAf(1,1,1,0.3), leftspinecolor=RGBAf(1,1,1,0.3),
           topspinevisible=false, rightspinevisible=false)

ax2 = Axis(fig[1, 2];
           backgroundcolor=panel, title="GPU Speedup",
           titlefont=:bold, titlecolor=:white,
           xlabel="Grid size", ylabel="GPU speedup  (CPU time / GPU time)",
           xlabelcolor=RGBAf(1,1,1,0.7), ylabelcolor=RGBAf(1,1,1,0.7),
           xticklabelcolor=:white, yticklabelcolor=:white,
           xgridcolor=RGBAf(1,1,1,0.07), ygridcolor=RGBAf(1,1,1,0.07),
           xticks=(1:length(labels), labels),
           bottomspinecolor=RGBAf(1,1,1,0.3), leftspinecolor=RGBAf(1,1,1,0.3),
           topspinevisible=false, rightspinevisible=false)

xs = 1:length(labels)
w  = 0.35

barplot!(ax1, xs .- w/2, cpu_times; width=w, color=cpu_col, label="CPU")
if gpu_available
    barplot!(ax1, xs .+ w/2, gpu_times; width=w, color=gpu_col, label="GPU")
end

for (i, tc) in enumerate(cpu_times)
    text!(ax1, i - w/2, tc; text=@sprintf("%.2fs", tc),
          align=(:center, :bottom), offset=(0, 4), fontsize=9, color=cpu_col)
end
if gpu_available
    for (i, tg) in enumerate(gpu_times)
        text!(ax1, i + w/2, tg; text=@sprintf("%.2fs", tg),
              align=(:center, :bottom), offset=(0, 4), fontsize=9, color=gpu_col)
    end
end

axislegend(ax1; position=:lt, backgroundcolor=panel, labelcolor=:white, framecolor=RGBAf(1,1,1,0.15))

speedups = gpu_available ? cpu_times ./ gpu_times : fill(NaN, length(cpu_times))

if gpu_available
    lines!(ax2, collect(xs), speedups; color=acc_col, linewidth=3)
    scatter!(ax2, collect(xs), speedups; color=acc_col, markersize=14)
    for (i, s) in enumerate(speedups)
        text!(ax2, i, s; text=@sprintf("%.1f×", s),
              align=(:center, :bottom), offset=(0, 8), fontsize=12, color=acc_col, font=:bold)
    end
    hlines!(ax2, [1.0]; color=RGBAf(1,1,1,0.25), linestyle=:dash, linewidth=1)
    text!(ax2, 1, 1.0; text="No speedup", align=(:left, :bottom), offset=(4, 4),
          fontsize=9, color=RGBAf(1,1,1,0.35))
end

gpu_name = gpu_available ? string(CUDA.name(CUDA.device())) : "N/A"
Label(fig[2, 1:2],
      "CPU: $(Sys.cpu_info()[1].model)   |   GPU: $gpu_name",
      fontsize=11, color=RGBAf(1,1,1,0.4), halign=:center, tellwidth=false)

colsize!(fig.layout, 1, Relative(0.5))
colsize!(fig.layout, 2, Relative(0.5))
rowgap!(fig.layout, 1, 16)
colgap!(fig.layout, 1, 24)

save("langmuir_benchmark.png", fig, px_per_unit=2)
@info "Plot saved → langmuir_benchmark.png"

fig

end # module LangmuirBenchmark