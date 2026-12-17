# Device equations and numerical conventions

## Variables and units

A semiconductor vertex carries electrostatic potential \(\phi\) and two log activities \(a,b\). A dielectric vertex carries only \(\phi\). The storage array has three columns everywhere and the solve removes fixed and inactive degrees of freedom. Set \(V_T=k_BT/q\), \(u=\phi/V_T\), \(F_n=-V_Ta\) and \(F_p=V_Tb\). The equilibrium reference of a metal is the intrinsic semiconductor level. With density reference \(N_0=10^{24}\ {\rm m}^{-3}\), a material offset \(s\) in units of \(V_T\), and optional band corrections \(w_n,w_p\),

\[
 n=n_i\exp(u+a+s+w_n),\qquad
 p=n_i\exp(-u+b-s+w_p).
\]

A positive doping value means ionized donors minus ionized acceptors. The internally scaled lengths use \(h_0=1\ {\rm nm}\), mobilities use \(\mu_0=0.1\ {\rm m^2/(V\,s)}\), and \(t_0=h_0^2/(\mu_0 V_T)\). The unit of charge is \(qN_0h_0^3\) and the unit of current is this charge divided by \(t_0\). Deck mobilities are in cm²/(V s), concentration in cm⁻³, fixed surface charge in signed elementary charges per cm² and absorbing velocities in cm/s. Raw face currents are in amperes.

## Discretization

The model uses Poisson's equation \(-\nabla\cdot(\epsilon\nabla\phi)=q(p-n+C)+\rho_f\) and one balance equation per carrier. Each carrier balance integrates outgoing particle flux and local recombination minus generation. The classic [Scharfetter–Gummel formulation](https://sesame.readthedocs.io/en/latest/physics/discretization.html) motivates the exponential fit along each edge. In dimensionless form take \(B(z)=z/(\exp z-1)\), and let \(U\) contain the signed electrostatic and material contributions to the logarithm of the relevant carrier density. With a positive geometry and mobility coefficient \(g_e\), the outward flux is

\[
 f_{ij}=g_e\exp(U_i) B(U_i-U_j)\left[\exp(a_i)-\exp(a_j)\right].
\]

The hole expression uses its own signed potential and log activity. The implementation evaluates the activity difference with an exponential-minus-one formula, uses a series near zero and retains a low-order part of each state update. One face value enters its two endpoint residuals with opposite signs. Open boundaries carry zero normal flux. Pair recombination has an identical particle rate for both species, so it cannot add net electric charge. A separate terminal check catches current imbalance after Newton convergence.

Cartesian regions use vertex-centered control volumes. Cells are split equally between their corner vertices. Material interfaces and window edges are inserted into the axes. Later regions take precedence. A 1D deck specifies cross-sectional area in nm² and a 2D deck specifies width in nm. A 3D deck integrates the supplied volume. The simple nanosheet template uses Robin gates, with optional independent sheets. The stack template resolves Si, an interfacial oxide, a high-permittivity dielectric and common source and drain blocks. The outer metal is an equipotential boundary. Spacer voids are insulating. Neither template includes interconnect parasitics.

Simplex meshes use lumped volumes and the negatives of the linear finite-element off-diagonal stiffness entries as edge coefficients. Only first-order elements are supported. The mesh audit rejects negative assembled couplings beyond roundoff, degeneracy, nonmanifold facets, conflicting fixed contacts and connected components without a reference boundary. The method does not implement a general discontinuous quasi-Fermi interface or thermionic heterojunction model. At a shared vertex the dominant semiconductor supplies the material parameters and semiconductor control volumes weight the dopant density. Abrupt material changes require independent verification.

## Transport and contacts

- Constant mobility uses the material value. The empirical concentration law interpolates between the low-impurity mobility and a lower bound using a material reference concentration and exponent. Edge mobility uses a harmonic mean.
- Optional saturation divides mobility by \(\sqrt{1+(\mu E/v_{\rm sat})^2}\). The selected driver is either an effective electric field or a quasi-Fermi drop. These choices are distinct model assumptions, especially near junctions. The default is electric driving. The implementation does not include a calibrated orientation-dependent surface model, atomistic physics or a ballistic treatment.
- SRH, Auger and radiative terms multiply the excess mass-action product. A prescribed generation rate is subtracted from the recombination rate. Empirical parameters are illustrative. Verify temperature behavior, degeneracy, recombination parameters and material offsets for a new technology.
- An ohmic terminal fixes the electrostatic and carrier activities consistently with charge neutrality. A Schottky contact fixes a reference surface potential and exchanges particles with two finite velocities. The Python ContactFlux law can replace this exchange. A metal fixes the potential of an explicit dielectric boundary. An ideal EOT gate contributes \(C_{\rm ox}A(\phi-V_g+\Phi_{\rm offset})\) with \(C_{\rm ox}=3.9\epsilon_0/{\rm EOT}\). Fixed interface charge can be integrated on explicit semiconductor–insulator faces.
- The terminal current sign is positive into the device. A cut current is positive along increasing coordinate. For a two-terminal bar driven from the positive x end these signs are opposite. Reconstructed point vectors use a local weighted least-squares projection of oriented face data. Integrate the original face values for quantitative flux checks.

## Nonlinear and linear solves

The initial state is a charge-neutral local estimate followed by an equilibrium Poisson solve. Coupled corrections can be activated in stages. Continuation changes the terminal voltages together, limits the update, retries a smaller bias increment on failure and retains the last successful state. The tangent predictor differentiates the preceding solution. The optional extrapolation predictor uses divided differences of up to three accepted collinear states. It restarts at direction changes or failed predictions.

The Jacobian is assembled as local blocks. Fixed and structurally zero entries are removed when forming the compressed linear system. Scaling divides each residual row by the largest coefficient magnitude in the corresponding row. Both scaled residual and update tolerances must be met. If the current or charge check is unsatisfactory the solver can retry with stricter numerical tolerances, log the original imbalance and check the new solution. An unacceptable point stays marked for review. A small nonlinear residual alone gives no error estimate relative to the underlying continuous device.

CPU options include SuperLU, optional PARDISO and GMRES with an incomplete factorization. On NVIDIA hardware, kernels assemble fluxes and partial derivatives, gather the compressed system, reduce the stopping metrics and apply the damped Newton update. The classical CUDA loop can retain states, factors and residuals on the device. [NVIDIA cuDSS](https://docs.nvidia.com/cuda/cudss/0.7.1/functions.html) performs the direct sparse solve. Its structural analysis is reused across compatible systems. Python laws, the augmented statistics and density-gradient blocks, parts of the predictor and AC assembly use the host. A single session uses the first visible CUDA device. Independent processes provide multiple GPU contexts.

## AC and quasi-static charge

A complex steady-state perturbation uses the convention \(\exp(+j\omega t)\). At a converged DC bias the solver forms

\[
 (J+j\omega M)\,\delta x = b,
 \qquad Y=\partial I/\partial V+j\omega\,\partial Q/\partial V.
\]

Each column drives one terminal by one volt. Rows observe currents into the device. The mass matrix includes carrier storage and the supported auxiliary equations. For a positive frequency the signed capacitance matrix is \(\mathrm{Im}\,Y/\omega\). At zero frequency this quotient is undefined and returned as null. Use the DC charge derivative when a static charge slope is required. An electrode charge derivative and the complete port capacitance may differ because carriers are stored inside the device.

The flux-form Jacobian action reduces cancellation at conducting contacts. For standard transport the program performs two residual-correction solves. The conductive diagonal uses common-mode invariance. The direct conductive matrix, its uncorrected gauge residual and the independently evaluated column KCL residual remain available. No column of the admittance matrix is forced to balance. See the independent [DEVSIM small-signal diode](https://github.com/devsim/devsim/blob/main/examples/diode/ssac_diode.py) for the voltage-source convention in the comparison.

## Confinement and statistics

An optional pair of auxiliary band corrections implements a density-gradient closure. In the isotropic case the electron quantum contribution is \(w=\hbar^2\nabla^2\sqrt{n}/(6m^* k_BT\sqrt n)\). The finite-volume discretization uses logarithmic density differences. By default the free surface has a natural boundary. A positive penetration length applies a finite-barrier Robin approximation on selected EOT or resolved dielectric faces. Fermi–Dirac statistics add a tabulated inverse normalized \(F_{1/2}\) correction with its derivative. The model assumes parabolic bands. The mass, boundary condition and effective densities of states all affect the answer.

A separate one-dimensional equilibrium reference in the confinement module solves a hard-wall envelope-function eigenproblem and Poisson self-consistently. Two valleys use longitudinal confinement mass 0.916 and in-plane mass 0.19. Four use the reverse normal mass and the geometric mean of the two in-plane masses. The 2D occupation of a subband at energy \(E_s\) measured from the Fermi level is \(g_v m_{\parallel} k_BT \log(1+\exp[-E_s/(k_BT)])/(\pi\hbar^2)\). Holes use local Fermi quadrature. Inspect the last occupied state, the depth and the mesh for convergence. The approximations are specific to equilibrium inversion normal to a (100) Si surface at 300 K. This calculation is not a quantum transport treatment for a transistor.

For context see the [QTCAD MOS capacitor example](https://docs.nanoacademic.com/qtcad/tutorials/device/moscap/), the [COMSOL density-gradient and Schrödinger–Poisson comparison](https://doc.comsol.com/6.4/doc/com.comsol.help.models.semicond.si_inversion_layer_density_gradient_and_schrodinger_poisson/si_inversion_layer_density_gradient_and_schrodinger_poisson.html) and [DEVSIM density-gradient examples](https://github.com/devsim/devsim_density_gradient). The bundled numerical examples use their own parameters and normalization.

## Sensitivities

For a scalar terminal observable \(g(x,\theta)\), the adjoint solves \(J^T\lambda=g_x^T\) and forms \(dg/d\theta=g_\theta-\lambda^TF_\theta\). The implicit derivative uses a sparse transpose solve. Partial parameter derivatives are computed by centered differences of assembled residuals and the direct terminal expression at fixed state. The perturbations recompute contacts and constitutive terms, including learned coefficients when selected. At a supported design boundary the difference is one-sided. A change of mesh connectivity invalidates this derivative. The supported adjoint is first order for built-in classical, statistical, density-gradient and Bohm models with ideal contacts. At equilibrium, carrier activities remain constant. The charge adjoint then uses Poisson plus the active band equations. See [the radial model](NANOWIRE.md) for the cylindrical area factors and the power-law quantum term.

## Three-sheet substrate and tunneling

See [GAA3D](GAA3D.md) for the signed local pair-generation term, oxide integration paths, terminal signs and checks on the connected and isolated silicon bodies.
