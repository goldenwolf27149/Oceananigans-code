using CUDA
using Oceananigans
using Printf
using Dates
using CairoMakie
using Oceananigans.Fields
using Oceananigans.AbstractOperations: volume

#Grid sizes to benchmark
grid_sizes = [(64, 32), (128, 64), (256, 128)]

cpu_times = Float64[]
gpu_times = Float64[]


# CPU runs

for (Nx, Nz) in grid_sizes

    @info "Running CPU: Nx=$Nx, Nz=$Nz"

    H = 1
    Lx = 2H

    grid = RectilinearGrid(size = (Nx, Nz),
                           x = (-Lx/2, Lx/2),
                           z = (-H, 0),
                           topology = (Bounded, Flat, Bounded))

    b★ = 1
    @inline bˢ(x, t, p) = - p.b★ * cos(2π * x / p.Lx)

    b_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(bˢ, parameters=(; b★, Lx)))

    Pr = 1
    Ra = 1e8

    ν = sqrt(Pr * b★ * Lx^3 / Ra)
    κ = ν / Pr

    model = NonhydrostaticModel(grid;
                                advection = WENO(),
                                timestepper = :RungeKutta3,
                                tracers = :b,
                                buoyancy = BuoyancyTracer(),
                                closure = ScalarDiffusivity(; ν, κ),
                                boundary_conditions = (; b=b_bcs))

    simulation = Simulation(model, Δt=1e-2, stop_time=15.0)

    conjure_time_step_wizard!(simulation, IterationInterval(50), cfl=0.7, max_Δt=1e-1)

    progress(sim) = @printf("Iter: % 6d, sim time: % 1.3f, wall time: % 10s, Δt: % 1.4f, advective CFL: %.2e, diffusive CFL: %.2e\n",
                            iteration(sim), time(sim), prettytime(sim.run_wall_time),
                            sim.Δt, AdvectiveCFL(sim.Δt)(sim.model), DiffusiveCFL(sim.Δt)(sim.model))

    simulation.callbacks[:progress] = Callback(progress, IterationInterval(50))

    t0 = now()
    run!(simulation)
    t1 = now()

    elapsed = (t1 - t0).value / 1000.0
    push!(cpu_times, elapsed)
    @info "CPU Nx=$Nx done in $(round(elapsed, digits=2))s"

end


# GPU runs


for (Nx, Nz) in grid_sizes

    @info "Running GPU: Nx=$Nx, Nz=$Nz"

    H = 1
    Lx = 2H

    grid = RectilinearGrid(GPU(), size = (Nx, Nz),
                           x = (-Lx/2, Lx/2),
                           z = (-H, 0),
                           topology = (Bounded, Flat, Bounded))

    b★ = 1
    @inline bˢ(x, t, p) = - p.b★ * cos(2π * x / p.Lx)

    b_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(bˢ, parameters=(; b★, Lx)))

    Pr = 1
    Ra = 1e8

    ν = sqrt(Pr * b★ * Lx^3 / Ra)
    κ = ν / Pr

    model = NonhydrostaticModel(grid;
                                advection = WENO(),
                                timestepper = :RungeKutta3,
                                tracers = :b,
                                buoyancy = BuoyancyTracer(),
                                closure = ScalarDiffusivity(; ν, κ),
                                boundary_conditions = (; b=b_bcs))

    simulation = Simulation(model, Δt=1e-2, stop_time=15.0)

    conjure_time_step_wizard!(simulation, IterationInterval(50), cfl=0.7, max_Δt=1e-1)

    progress(sim) = @printf("Iter: % 6d, sim time: % 1.3f, wall time: % 10s, Δt: % 1.4f, advective CFL: %.2e, diffusive CFL: %.2e\n",
                            iteration(sim), time(sim), prettytime(sim.run_wall_time),
                            sim.Δt, AdvectiveCFL(sim.Δt)(sim.model), DiffusiveCFL(sim.Δt)(sim.model))

    simulation.callbacks[:progress] = Callback(progress, IterationInterval(50))

    t0 = now()
    run!(simulation)
    t1 = now()

    elapsed = (t1 - t0).value / 1000.0
    push!(gpu_times, elapsed)
    @info "GPU Nx=$Nx done in $(round(elapsed, digits=2))s"

end


# Plot

labels = ["$(Nx)×$(Nz)" for (Nx, Nz) in grid_sizes]

@info "=== RESULTS ==="
for i in 1:length(grid_sizes)
    @info "  $(labels[i]): CPU=$(round(cpu_times[i], digits=2))s, GPU=$(round(gpu_times[i], digits=2))s"
end

fig = Figure(size = (800, 520))

ax = Axis(fig[1, 1],
          xlabel = "Grid size",
          ylabel = "Time (seconds)",
          title = "CPU vs GPU: Horizontal Convection Simulation (15 Seconds)",
          xticks = (1:length(labels), labels))

n = length(grid_sizes)
bp1 = barplot!(ax, (1:n) .- 0.2, cpu_times; width=0.35, color=:steelblue, label="CPU")
bp2 = barplot!(ax, (1:n) .+ 0.2, gpu_times; width=0.35, color=:seagreen,  label="GPU")

# Labels inside bars
for i in 1:n
    text!(ax, i - 0.2, cpu_times[i] / 2;
          text = "$(round(cpu_times[i], digits=1))s",
          align = (:center, :center),
          fontsize = 13,
          color = :white,
          font = :bold)
    text!(ax, i + 0.2, gpu_times[i] / 2;
          text = "$(round(gpu_times[i], digits=1))s",
          align = (:center, :center),
          fontsize = 13,
          color = :white,
          font = :bold)
end

axislegend(ax, position=:lt)

# Hardware specs label at bottom (Based on my hardware specs)
Label(fig[2, 1],
      "CPU: Intel Core Ultra 9 275HX    |    GPU: NVIDIA GeForce RTX 5070 Mobile 8GB",
      fontsize = 12,
      color = :gray40,
      tellwidth = false)

save("cpu_vs_gpu_scaling.png", fig)

fig