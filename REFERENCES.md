# References

This file gathers literature cited by PharmaPy source, tests, and documentation.

## Solid-Liquid Separation and Drying

- Destro, F.; Hur, I.; Wang, V.; Abdi, M.; Feng, X.; Wood, E.; Coleman, S.;
  Firth, P.; Barton, A.; Barolo, M.; Nagy, Z. K. (2021). Mathematical modeling
  and digital design of an intensified filtration-washing-drying unit for
  pharmaceutical continuous manufacturing. Chemical Engineering Science, 244,
  116803. DOI: https://doi.org/10.1016/j.ces.2021.116803.

## Crystallization Population Balances

- Golub, G. H.; Welsch, J. H. (1969). Calculation of Gauss quadrature rules.
  Mathematics of Computation, 23, 221-230.
  DOI: https://doi.org/10.1090/S0025-5718-69-99647-1.
- Hounslow, M. J.; Ryall, R. L.; Marshall, V. R. (1988). A discretized population
  balance for nucleation, growth, and aggregation. AIChE Journal, 34(11),
  1821-1832. DOI: https://doi.org/10.1002/aic.690341108.
- Kumar, J.; Peglow, M.; Warnecke, G.; Heinrich, S.; Mörl, L. (2006). Improved
  accuracy and convergence of discretized population balance for aggregation:
  The cell average technique. Chemical Engineering Science, 61(10), 3327-3342.
  DOI: https://doi.org/10.1016/j.ces.2005.12.014. Agglomeration of
  `FVMKernelSources`.
- Kumar, J.; Warnecke, G.; Peglow, M.; Heinrich, S. (2009). Comparison of
  numerical methods for solving population balance equations incorporating
  aggregation and breakage. Powder Technology, 189(2), 218-229.
  DOI: https://doi.org/10.1016/j.powtec.2008.04.014.
- Kumar, S.; Ramkrishna, D. (1996). On the solution of population balance
  equations by discretization - I. A fixed pivot technique. Chemical Engineering
  Science, 51(8), 1311-1332. DOI: https://doi.org/10.1016/0009-2509(96)88489-2.
  Breakage of `FVMKernelSources` and the fragment `grid_counts`.
- Lage, P. L. C. (2002). Comments on the "An analytical solution to the
  population balance equation with coalescence and breakage - the special case
  with constant number of particles" by D.P. Patil and J.R.G. Andrews. Chemical
  Engineering Science, 57(19), 4253-4254.
  DOI: https://doi.org/10.1016/S0009-2509(02)00369-X.
- Marchisio, D. L.; Vigil, R. D.; Fox, R. O. (2003). Quadrature method of moments
  for aggregation-breakage processes. Journal of Colloid and Interface Science,
  258, 322-334. DOI: https://doi.org/10.1016/S0021-9797(02)00054-1.
- McGraw, R. (1997). Description of aerosol dynamics by the quadrature method of
  moments. Aerosol Science and Technology, 27, 255-265.
  DOI: https://doi.org/10.1080/02786829708965471.
- Patil, D. P.; Andrews, J. R. G. (1998). An analytical solution to continuous
  population balance model describing floc coalescence and breakage - a special
  case. Chemical Engineering Science, 53(3), 599-601.
  DOI: https://doi.org/10.1016/S0009-2509(97)00314-X.
- Scott, W. T. (1968). Analytic studies of cloud droplet coalescence I. Journal of
  the Atmospheric Sciences, 25, 54-65.
  DOI: https://doi.org/10.1175/1520-0469(1968)025<0054:ASOCDC>2.0.CO;2.
- Smoluchowski, M. (1917). Versuch einer mathematischen Theorie der
  Koagulationskinetik kolloider Lösungen. Zeitschrift für Physikalische Chemie,
  92, 129-168. DOI: https://doi.org/10.1515/zpch-1918-9209.
- Wheeler, J. C. (1974). Modified moments and Gaussian quadratures. Rocky Mountain
  Journal of Mathematics, 4, 287-296. DOI: https://doi.org/10.1216/RMJ-1974-4-2-287.
- Ziff, R. M.; McGrady, E. D. (1985). The kinetics of cluster fragmentation and
  depolymerisation. Journal of Physics A, 18, 3027-3037.
  DOI: https://doi.org/10.1088/0305-4470/18/15/026.

## Powder Feeding

- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Appendix A, feeder
  parameters of `LossInWeightFeeder` examples and tests.
- Tian, G.; Koolivand, A.; Arden, N. S.; Lee, S.; O'Connor, T. F. (2019). Quality
  risk assessment and mitigation of pharmaceutical continuous manufacturing
  using flowsheet modeling approach. Computers and Chemical Engineering, 129,
  106508. DOI: https://doi.org/10.1016/j.compchemeng.2019.06.033. Eqs. 2 to 4,
  `FeedFactor.from_vertical_stress`.
- Wang, Z.; Escotet-Espinoza, M. S.; Ierapetritou, M. (2017). Process analysis
  and optimization of continuous pharmaceutical manufacturing using flowsheet
  models. Computers and Chemical Engineering, 107, 77-91.
  DOI: https://doi.org/10.1016/j.compchemeng.2017.02.030. Eq. 3, `FeedFactor`.

## Powder Blending

- Portillo, P. M.; Muzzio, F. J.; Ierapetritou, M. G. (2008). Using compartment
  modeling to investigate mixing behavior of a continuous mixer. Journal of
  Pharmaceutical Innovation, 3(3), 161-174.
  DOI: https://doi.org/10.1007/s12247-008-9036-0. Origin of the compartment
  description of a continuous blender.
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Appendix B and Table
  B.6, `ContinuousBlender` examples and tests.
- Su, Q.; Moreno, M.; Giridhar, A.; Reklaitis, G. V.; Nagy, Z. K. (2017). A
  systematic framework for process control design and risk analysis in
  continuous pharmaceutical solid-dosage manufacturing. Journal of
  Pharmaceutical Innovation, 12(4), 327-346.
  DOI: https://doi.org/10.1007/s12247-017-9297-6. Eq. A18 and Table 3,
  `ContinuousBlender` balances and rate parameters.

## Dry Granulation

- Hsu, S.-H.; Reklaitis, G. V.; Venkatasubramanian, V. (2010). Modeling and
  control of roller compaction for pharmaceutical manufacturing. Part I:
  Process dynamics and control framework. Journal of Pharmaceutical
  Innovation, 5, 14-23. DOI: https://doi.org/10.1007/s12247-010-9076-0. Eqs.
  12 and 13, roll pressure and roll speed lags of `RollerCompactor`; Eq. 5,
  distance between the rolls in the force factor of `JohansonCompaction`.
- Huang, Y.-S.; Lagare, R. B.; Bailey, P.; Sixon, D.; Gonzalez, M.; Nagy, Z. K.;
  Reklaitis, G. V. (2024). Hybrid model development and nonlinear model
  predictive control implementation for continuous dry granulation process.
  Computers and Chemical Engineering, 183, 108586.
  DOI: https://doi.org/10.1016/j.compchemeng.2024.108586. Eqs. 1 to 11,
  `JohansonCompaction`; Tables 2 to 4, compactor, measured ribbons and
  parameter sets of the `RollerCompactor` examples and tests; Eq. 12,
  `BimodalWeibull`; Eqs. 13 and 14, `NetworkGranuleSize`; Table 5, the
  milling runs in `PharmaPy/data/ribbon_milling_huang_2024.csv` behind
  `LinearGranuleSize`; Fig. 8, errors of the linear regression and of the
  network.
- Johanson, J. R. (1965). A rolling theory for granular solids. Journal of
  Applied Mechanics, 32(4), 842-848. DOI: https://doi.org/10.1115/1.3627325.
  Rolling theory behind `JohansonCompaction`.
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Appendix C and Table
  C.7, `RollerCompactor` examples and tests; Appendix D, `RibbonMill` and
  `NetworkGranuleSize`; Table 3, mill settings of the `RibbonMill` examples
  and tests.

## Tableting

- Bachawala, S. (2024). Rational function framework to integrate tableting
  reduced order models with upstream unit operations. PhD thesis, Purdue
  University. DOI: https://doi.org/10.25394/PGS.27214431.v1. Table 4.17 and
  section 4.2, filling regression of the `TabletPress` examples and tests.
- Bachawala, S.; Nasilowski, D. T.; Gonzalez, M. (2025). Rational
  function-based approach for integrating tableting reduced-order models with
  upstream unit operations: Lubricants and glidants case study.
  Pharmaceuticals, 18(10), 1514. DOI: https://doi.org/10.3390/ph18101514.
  Eq. 4 and Tables 5 and 6, `FillingEfficacy`; Eqs. 2 and 9, `DieTooling`;
  Eqs. 5 to 8, `TabletCompaction`.
- Gonzalez, M. (2019). Generalized loading-unloading contact laws for
  elasto-plastic spheres with bonding strength. Journal of the Mechanics and
  Physics of Solids, 122, 633-656.
  DOI: https://doi.org/10.1016/j.jmps.2018.09.023. Elastic recovery of
  `TabletCompaction`.
- Huang, Y.-S. (2023). Digital twin development and advanced process control
  for continuous pharmaceutical manufacturing. PhD thesis, Purdue University.
  DOI: https://doi.org/10.25394/PGS.23735379.v1. Eqs. 3.16 and 3.17, hopper
  of `TabletPress`; Eqs. 4.9 to 4.11, pre-compression force.
- Kawakita, K.; Lüdde, K.-H. (1971). Some considerations on powder compression
  equations. Powder Technology, 4(2), 61-68.
  DOI: https://doi.org/10.1016/0032-5910(71)80001-3. Compression equation of
  `TabletCompaction`.
- Kuentz, M.; Leuenberger, H. (2000). A new theoretical approach to tablet
  strength of a binary mixture consisting of a well and a poorly compactable
  substance. European Journal of Pharmaceutics and Biopharmaceutics, 49(2),
  151-159. DOI: https://doi.org/10.1016/S0939-6411(99)00078-8. Tensile
  strength of `TabletCompaction`.
- Shahab, M.; Bachawala, S.; Gonzalez, M.; Nagy, Z.; Reklaitis, G. (2025). A
  hybrid system for design space estimation in a rotary tablet press.
  International Journal of Pharmaceutics, 678, 125663.
  DOI: https://doi.org/10.1016/j.ijpharm.2025.125663. Section 3.1, press
  settings of the tablets behind the filling regression of the `TabletPress`
  examples and tests.
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Appendix E,
  `DieTooling`, `FillingEfficacy`, `TabletCompaction` and `TabletPress`;
  Tables 1 and E.8, press, powder and settings of the `TabletPress` examples
  and tests.

## Tablet Quality

- Hilden, J.; Schrad, M.; Kuehne-Willmore, J.; Sloan, J. (2012). A
  first-principles model for prediction of product dose uniformity based on
  drug substance particle size distribution. Journal of Pharmaceutical
  Sciences, 101(7), 2364-2371. DOI: https://doi.org/10.1002/jps.23130.
  Eqs. 7 and 11 to 13, D[6,3] and mean particle mass of
  `ParticlePopulation`; Eq. 17, `ContentUniformity`; Eq. 18, lognormal
  sizes; Example 1, Table 1 and the text on a bidisperse powder, published
  values of the tests and examples.
- Rohrs, B. R.; Amidon, G. E.; Meury, R. H.; Secreast, P. J.; King, H. M.;
  Skoug, C. J. (2006). Particle size limits to meet USP content uniformity
  criteria for tablets and capsules. Journal of Pharmaceutical Sciences,
  95(5), 1049-1059. DOI: https://doi.org/10.1002/jps.20587. Appendix I, the
  equation of Johnson (1972, Pharm. Acta Helv. 47, 546-559, as cited there)
  behind `ContentUniformity`; section "Number of Particles Described by
  Poisson Distribution", excipient load; Tables 1 and 2, USP 28 criteria of
  the `ContentUniformity` example.
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Eq. 5,
  `ContentUniformity`; Table 1, densities of the `ContentUniformity` examples
  and tests; Table 2, limit of the content uniformity.

## Tablet Dissolution

- Ferdoush, S.; Gonzalez, M. (2024). A two-stage mechanistic reduced-order
  model of pharmaceutical tablet dissolution: Population balance modeling and
  tablet wetting functions. International Journal of Pharmaceutics, 664,
  124635. DOI: https://doi.org/10.1016/j.ijpharm.2024.124635. Eqs. 5, 6 and
  9, `CrystalDissolution` at a constant rate; Eqs. 19 to 22, `WettingFront`;
  Eq. 23, `DissolvingTablet`; Eq. 29, `exponential_capillary_radius`; Tables
  1 to 3 and 7 and Section 5.2, parameters and tablets of the examples and
  tests.
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. Computers and Chemical Engineering, 209, 109593.
  DOI: https://doi.org/10.1016/j.compchemeng.2026.109593. Eqs. 6 to 8,
  dissolution of directly compressed tablets; Table 2, limit of the
  dissolution time; Tables 1 and E.8, press and densities of the
  `SinkDissolution` example.
- Yang, M.-H.; Rossi, F.; Zhang, X.; Reklaitis, G. V.; Nagy, Z. K. (2026).
  Predictive population balance modeling of pharmaceutical tablet
  disintegration and dissolution behavior. International Journal of
  Pharmaceutics, 701, 127084.
  DOI: https://doi.org/10.1016/j.ijpharm.2026.127084. Eq. 6, size-dependent
  rate of `CrystalDissolution`; Eqs. 13 and 16, `FirstOrderRelease`; Eqs.
  16 to 18, `DissolvingTablet`; Eq. 14, `kozeny_carman_capillary_radius`;
  Tables 3, 4 and 8 and Sections 3.3, 4.1 and 4.6, parameters of the
  examples and tests.

## Numerical Linear Algebra

- Golub, G. H.; Van Loan, C. F. (2013). Matrix Computations, 4th ed. Johns
  Hopkins University Press, Baltimore. ISBN: 978-1-4214-0794-4.
- van der Sluis, A. (1969). Condition numbers and equilibration of matrices.
  Numerische Mathematik, 14(1), 14-23. DOI:
  https://doi.org/10.1007/BF02165096.

## Numerical Optimization

- Nocedal, J.; Wright, S. J. (2006). Numerical Optimization, 2nd ed.
  Springer Series in Operations Research and Financial Engineering.
  Springer, New York. ISBN: 978-0-387-30303-1. DOI:
  https://doi.org/10.1007/978-0-387-40065-5. Section 8.1, eq. (8.5): error
  bound of forward-difference derivatives (default `jacobian_rtol` and
  sensitivity error model of `ParameterEstimation.get_identifiability`).
  Section 8.1, central differences: step proportional to the cube root of
  the output accuracy (`jac_module.CENTRAL_DIFFERENCE_REL_STEP` and the
  step choice of `ParameterEstimation.check_derivatives`).

## Parameter Identifiability

- Brun, R.; Reichert, P.; Künsch, H. R. (2001). Practical identifiability
  analysis of large environmental simulation models. Water Resources
  Research, 37(4), 1015-1030. DOI: https://doi.org/10.1029/2000WR900350.
  Collinearity index of `StatsModule.IdentifiabilityReport`.
