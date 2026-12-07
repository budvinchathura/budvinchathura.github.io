---
layout: research
title: "Finch-V2"
summary: Automated Code Generation for multi-physics Finite Element Solvers with Modern Compilers
---

Finch-V2 is a complete rewrite of the legacy [Finch version 1](https://github.com/paralab/Finch). It allows domain scientists to rapidly prototype
mathematical models (PDEs) and their implementations using the Finite Element Method. Users can provide the PDE specification as a single script which closely
resembles its mathematical notation. It has native support for efficient code generation through MLIR/IREE for multiple backends: x86, ARM, CUDA, HIP.

```julia
# 2-D heat equation on the unit square with a mix of Dirichlet and Neumann boundaries. 

using Finch
# device can be cpu, cuda, hip
init_finch("heat_2d_mixed_bc"; target = MLIRTarget(device = :cuda))

domain(2); mesh(MESH_QUAD; elsperdim = 40); function_space(order = 3)

u = variable("u")
test_symbol("v")

# Side walls: cold Dirichlet.
boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

# Bottom wall: Gaussian heat injection. 
coefficient("h3", (x, y, z, t) -> -0.75 * exp(-50*(x - 0.5)^2))

# Initial condition: warm blob upper-right, cold spot lower-left.
initial(u,
    (x, y, z, t) -> 0.8 * exp(-40 * ((x - 0.7)^2 + (y - 0.7)^2)) -
                    0.4 * exp(-40 * ((x - 0.3)^2 + (y - 0.3)^2)))

# Backward Euler, 250 steps over t ∈ [0, 0.5].
# Snapshot every 5 steps
time_interval(0.5)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.002, snapshot_every = 5)

# Heat equation with diffusivity κ = 0.05.
# Bottom-wall flux as a boundary-measure term: `∂u/∂n = h` contributes
# `+h*v*ds(bid)` to the residual
weak_form(u, "Dt(u)*v + 0.05*grad(u)*grad(v) + h3*v*ds(3)")
solve(u)
```
<div style="text-align: center;">
<video width="75%" controls preload="metadata">
  <source src="https://share.budvin.org/portfolio-assets/head_2d_mixed_bc.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>
<br>
2D heat equation with Neumann boundary at the bottom wall with a Gaussian heat
injection. Side walls maintain cold Dirichlet.
</div>

<br>

Finch-V2 is capable of modeling more complex coupled PDE systems with user specified linearization strategies, custom time-stepping options and other
configurations. The following example shows Navier-Stokes coupled with Cahn-Hilliard system. $c$ and $\mu$ in Cahn-Hilliard system are solved in a tightly
coupled fashion. Navier Stokes uses a linearized velocity projection method. The two
systems are coupled using block-iterative method. All these choices are easily modeled by a single script in Finch-V2.
<div>
    <p style="margin: 0; ">$$\underbrace{\partial_t c + \mathbf u\cdot\nabla c}_{\text{carried by the flow}}
      = \underbrace{\nabla\cdot(M\nabla\mu)}_{\text{interface relaxes}},
      \qquad \mu = \underbrace{c^3 - c}_{\text{two phases}} \;\underbrace{-\,\varepsilon^2\Delta c}_{\text{interface energy}}$$</p>
    <p style="margin: 0.6rem 0 0; ">$$\underbrace{\partial_t\mathbf u + \mathbf u\cdot\nabla\mathbf u}_{\text{acceleration}}
      + \underbrace{\nabla p}_{\text{pressure}}
      = \underbrace{\nu\,\Delta\mathbf u}_{\text{viscosity}}
      + \underbrace{S_f\,\mu\,\nabla c}_{\text{surface tension}}
      + \underbrace{b\,\tfrac{1-c}{2}\,\mathbf e_y}_{\text{buoyancy of the gas}},
      \qquad \underbrace{\nabla\cdot\mathbf u = 0}_{\text{incompressible}}$$</p>
</div>
<div>
    <div class="pipeline">
      <span class="stage solve">solve $c, \mu$ together (Newton)</span><span class="arrow">&rarr;</span>
      <span class="stage solve">solve $\mathbf v$</span><span class="arrow">&rarr;</span>
      <span class="stage solve">solve $\delta p$</span><span class="arrow">&rarr;</span>
      <span class="stage solve">solve $\mathbf u$</span><span class="arrow">&rarr;</span>
      <span class="stage">$p \mathrel{+}= \delta p$</span>
      <span class="loop">&nbsp;&nbsp;&#8635; twice per step</span>
    </div>
</div>
```julia
weak_form(c,  "Dt(c)*w - c*dot(u, grad(w)) + mob*dot(grad(mu), grad(w))")     # Cahn-Hilliard
weak_form(mu, "mu*w - (c*c*c - c)*w - eps2*dot(grad(c), grad(w))")
step_schedule(
    segregated(monolithic(c, mu; nonlinear = nonlinear_solver(rtol = 1e-8, max_iter = 15)),
               v, with(dp; linear = linear_solver(method = :cg, tol = 1e-10)), with(u; linear = :cg),
               update(p => "p + dp"); 
               max_iter = 2),     # 2 iterations block iterative
    with(omega; linear = :cg),
    monitor("area", "0.5*(1 - c)"), monitor("rise", "u[2]*0.5*(1 - c)"), monitor("mass", "c"))
```

<div style="text-align: center;">
<video width="75%" controls preload="metadata">
  <source src="https://share.budvin.org/portfolio-assets/rising_bubbles.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>
<br>
Scalar field $c$ in Cahn-Hilliard (+1=liquid, -1=gas) with the Navier-Stokes
velocity field.
</div>

<br><br>
Finch-V2 offers a rich feature set to model many different combinations of techniques:
- user specified linearization techniques
- custom time stepper schemes using previous time step values
- block-iterative vs monolithic coupling
- linear/non-linear solver settings, configurations tailored for each step
- non-linear, coupled boundary conditions
- efficiently run on shared memory parallelism or GPU with just one configuration change

Finch-V2 is not yet publicly released. We plan to release a stable version soon
with an accompanying manuscript.

