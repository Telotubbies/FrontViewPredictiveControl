# Research Bibliography

Phase 1 Research team · 2026-11-25

## How to read this list

**Verification.** A dedicated literature agent checked every entry against a primary or authoritative index: the publisher or DOI page, arXiv, DBLP, TRID, iso.org or EUR-Lex. It used WebSearch and WebFetch. The lead architect checked entries R49–R53 the same way.

**Status**

| Status | Meaning |
|---|---|
| **VERIFIED** | Citation fields confirmed against a primary or authoritative index |
| **PARTIAL** | One or more fields come only from secondary sources, and the entry says which |
| **UNVERIFIED** | Not confirmed; do not rely on it |

**Rules for citing results**
- A numeric result is quoted only if it was read from the paper or its abstract.
- If the results are marked "not verified", the entry is cited for its method only.
- **No standard is cited for numeric thresholds**, because the content of the standards was not read.

**Evidence classes**

| Class | Meaning |
|---|---|
| E1 | Peer-reviewed, real vehicle |
| E2 | Peer-reviewed, simulation or benchmark |
| E3 | Peer-reviewed theory or method |
| E4 | Textbook or survey |
| E5 | Standard, regulation or protocol |
| E6 | Preprint or technical report |
| E7 | Software documentation |

## Key mapping (provisional keys used in the Phase 3 drafts → IDs)

| Draft key | ID | Draft key | ID |
|---|---|---|---|
| R-Rajamani | R01 | R-Kong2015 | R02 |
| R-Snider2009 | R04 | R-Coulter1992 | R05 |
| R-Hoffmann2007 | R06 | R-Mayne2000 | R08 |
| R-Diehl-RTI | R10 | R-acados | R11 |
| R-OSQP | R14 | R-Werling2010 | R16 |
| R-Treiber2000 | R17 | R-Harel1987 | R19 |
| R-Colledanchise2018 | R20 | R-Ronneberger2015 | R23 |
| R-Howard2017 | R24 | R-DSUNet | R25 |
| R-Aly2008 | R31 | R-Bertozzi1998 | R32 |
| R-Kalman1960 | R34 | R-WelchBishop | R35 |
| R-EuroNCAP-AEB | R40 | R-ISO15622 | R41 |
| R-Hayward1972 | R47 | R-Polack2017 | R49 |
| R-Kerrigan-Maciejowski | R50 | R-Sha2001 | R51 |
| R-RamadgeWonham1987 | R52 | R-SCXML | R53 |

---

## A. Vehicle models and control

| ID | Citation | DOI / URL | Class | Status | What we use it for, and verified findings |
|---|---|---|---|---|---|
| R01 | R. Rajamani, *Vehicle Dynamics and Control*, 2nd ed., Springer, 2012 | 10.1007/978-1-4614-1433-9 | E4 | VERIFIED | Kinematic and dynamic bicycle models, lane-keeping error dynamics, ACC and cruise control design (table of contents verified) |
| R02 | J. Kong, M. Pfeiffer, G. Schildbach, F. Borrelli, "Kinematic and dynamic vehicle models for autonomous driving control design," IEEE IV 2015, pp. 1094–1099 | 10.1109/IVS.2015.7225830 | E1 | VERIFIED (full text) | Hyundai Azera test vehicle, L = 2.843 m, MPC with 1.6 s horizon. Open-loop 4-step error: kinematic model 0.33 m at 200 ms vs 0.40 m at 100 ms. Closed-loop mean error: 0.03 m stop-and-go, 0.41 m at 10 m/s, 1.08 m at 15 m/s sinusoid. Error grows with lateral acceleration. |
| R03 | B. Paden et al., "A survey of motion planning and control techniques for self-driving urban vehicles," IEEE T-IV 1(1), 2016 | 10.1109/TIV.2016.2578706; arXiv:1604.07446 | E4 | PARTIAL (DOI secondary) | Layered architecture; Pure Pursuit, Stanley and MPC |
| R04 | J. M. Snider, "Automatic steering methods for autonomous automobile path tracking," CMU-RI-TR-09-08, 2009 | ri.cmu.edu | E6 | VERIFIED (abstract) | "No approach works well in all applications"; combining methods may help. Detailed numbers not verified. |
| R05 | R. C. Coulter, "Implementation of the pure pursuit path tracking algorithm," CMU-RI-TR-92-01, 1992 | ri.cmu.edu | E6 | VERIFIED | Pure Pursuit derivation, γ = 2x/l² |
| R06 | G. M. Hoffmann, C. J. Tomlin, M. Montemerlo, S. Thrun, "Autonomous automobile trajectory tracking for off-road driving…," ACC 2007, pp. 2296–2301 | 10.1109/ACC.2007.4282788 | E1 | VERIFIED (citation) | Stanley steering law. **The convergence claim in our maths doc is not verified from the paper; treat it as UNVERIFIED.** |
| R07 | P. Falcone, F. Borrelli, J. Asgari, H. E. Tseng, D. Hrovat, "Predictive active steering control for autonomous vehicle systems," IEEE TCST 15(3):566–580, 2007 | 10.1109/TCST.2007.894653 | E1 | VERIFIED | NMPC vs LTV-MPC; LTV is cheaper (abstract) |
| R08 | D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert, "Constrained model predictive control: Stability and optimality," Automatica 36(6):789–814, 2000 | 10.1016/S0005-1098(99)00214-9 | E3 | VERIFIED | Terminal cost and terminal set as stability conditions |
| R09 | J. B. Rawlings, D. Q. Mayne, M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill, 2017 | sites.engineering.ucsb.edu/~jbraw/mpc | E4 | VERIFIED | MPC formulation and transcription |
| R10 | M. Diehl, H. G. Bock, J. P. Schlöder, "A real-time iteration scheme for nonlinear optimization in optimal feedback control," SIAM J. Control Optim. 43(5):1714–1736, 2005 | 10.1137/S0363012902400713 | E3 | VERIFIED | RTI: one SQP iteration per sample |
| R11 | R. Verschueren et al., "acados — a modular open-source framework for fast embedded optimal control," Math. Prog. Comp. 14(1):147–183, 2022 | 10.1007/s12532-021-00208-8 | E3/E7 | VERIFIED | Fast NMPC candidate |
| R12 | J. A. E. Andersson et al., "CasADi…," Math. Prog. Comp. 11(1):1–36, 2019 | 10.1007/s12532-018-0139-4 | E3/E7 | VERIFIED | Current MPC modelling layer |
| R13 | A. Wächter, L. T. Biegler, "On the implementation of an interior-point filter line-search algorithm…," Math. Prog. 106(1):25–57, 2006 | 10.1007/s10107-004-0559-y | E3 | VERIFIED | IPOPT; iteration count varies, hence the time cap |
| R14 | B. Stellato et al., "OSQP: an operator splitting solver for quadratic programs," Math. Prog. Comp. 12(4):637–672, 2020 | 10.1007/s12532-020-00179-2 | E3 | VERIFIED | QP solver for LTV-MPC |
| R15 | A. Liniger, A. Domahidi, M. Morari, "Optimization-based autonomous racing of 1:43 scale RC cars," OCAM 36(5):628–647 | 10.1002/oca.2123 (secondary) | E1 | PARTIAL | Real-time MPC at 50 Hz (abstract) |

## B. Planning, behaviour and supervision

| ID | Citation | DOI / URL | Class | Status | Use and findings |
|---|---|---|---|---|---|
| R16 | M. Werling, J. Ziegler, S. Kammel, S. Thrun, "Optimal trajectory generation for dynamic street scenarios in a Frenét frame," ICRA 2010, pp. 987–993 | 10.1109/ROBOT.2010.5509799 | E2 | VERIFIED | Frenet frame; quintic lateral trajectories, for lane change |
| R17 | M. Treiber, A. Hennecke, D. Helbing, "Congested traffic states in empirical observations and microscopic simulations," Phys. Rev. E 62(2):1805–1824, 2000 | 10.1103/PhysRevE.62.1805 | E3 | VERIFIED | The Intelligent Driver Model (IDM) |
| R18 | S. Shalev-Shwartz, S. Shammah, A. Shashua, "On a formal model of safe and scalable self-driving cars," arXiv:1708.06374, 2017 | arXiv | E6 | VERIFIED | RSS safe longitudinal distance d_min |
| R19 | D. Harel, "Statecharts: a visual formalism for complex systems," Sci. Comput. Program. 8(3):231–274, 1987 | 10.1016/0167-6423(87)90035-9 | E3 | VERIFIED | Hierarchical and orthogonal states |
| R20 | M. Colledanchise, P. Ögren, *Behavior Trees in Robotics and AI*, CRC, 2018 | 10.1201/9780429489105 | E4 | VERIFIED | Behaviour trees as an alternative to state machines |
| R21 | J. Ziegler et al., "Making Bertha drive…," IEEE ITS Mag. 6(2):8–20, 2014 | 10.1109/MITS.2014.2306552 | E1 | VERIFIED | About 103 km autonomous route (abstract) |
| R22 | M. Montemerlo et al., "Junior: The Stanford entry in the Urban Challenge," JFR 25(9):569–597, 2008 | 10.1002/rob.20258 (secondary) | E1 | PARTIAL | Finite state machine as the behaviour layer |

## C. Lane perception

| ID | Citation | DOI / URL | Class | Status | Use and findings |
|---|---|---|---|---|---|
| R23 | O. Ronneberger, P. Fischer, T. Brox, "U-Net…," MICCAI 2015, LNCS 9351:234–241 | 10.1007/978-3-319-24574-4_28 | E2 | VERIFIED | Base network |
| R24 | A. G. Howard et al., "MobileNets…," arXiv:1704.04861, 2017 | arXiv | E6 | VERIFIED | Depthwise-separable convolution; cost ratio ≈ 1/N + 1/D_K² |
| R25 | D.-H. Lee, J.-L. Liu, "End-to-end deep learning of lane detection and path prediction for real-time autonomous driving," SIVP 17:199–205, 2023 | 10.1007/s11760-022-02222-2 (metadata); arXiv:2102.04738 | E2 | PARTIAL (journal page not opened) | DSUNet. Abstract, verbatim: "5.16x lighter in model size and 1.61x faster in inference than UNet." Their hardware, not reproduced here. |
| R26 | D. Neven et al., "Towards end-to-end lane detection: an instance segmentation approach," IEEE IV 2018, pp. 286–291 | 10.1109/IVS.2018.8500547 | E2 | VERIFIED | LaneNet with learned homography (H-Net); 50 fps (abstract) |
| R27 | X. Pan et al., "Spatial as deep: Spatial CNN…," AAAI 2018 | arXiv:1712.06080 | E2 | VERIFIED | SCNN; CULane dataset |
| R28 | Z. Qin, H. Wang, X. Li, "Ultra fast structure-aware deep lane detection," ECCV 2020 | 10.1007/978-3-030-58586-0_17 | E2 | VERIFIED | Row-anchor detection, 300+ FPS for the light version (abstract) |
| R29 | T. Zheng et al., "CLRNet…," CVPR 2022, pp. 898–907 | 10.1109/CVPR52688.2022.00097 | E2 | VERIFIED | State-of-the-art reference |
| R30 | TuSimple lane detection benchmark, 2017 | github.com/TuSimple/tusimple-benchmark | E7 | PARTIAL | External benchmark |
| R31 | M. Aly, "Real time detection of lane markers in urban streets," IEEE IV 2008, pp. 7–12 | 10.1109/IVS.2008.4621152 | E2 | VERIFIED | Top-view (IPM) projection, RANSAC, flat-road assumption |
| R32 | M. Bertozzi, A. Broggi, "GOLD…," IEEE TIP 7(1):62–81, 1998 | 10.1109/83.650851 | E1 | VERIFIED | Original IPM work; flat road |
| R33 | J. C. McCall, M. M. Trivedi, "Video-based lane estimation and tracking for driver assistance…," IEEE T-ITS 7(1):20–37, 2006 | 10.1109/TITS.2006.869595 | E4/E1 | VERIFIED | Evaluation methodology for lane tracking |
| R34 | R. E. Kalman, "A new approach to linear filtering and prediction problems," J. Basic Eng. 82(1):35–45, 1960 | 10.1115/1.3662552 | E3 | VERIFIED | Kalman filter |
| R35 | G. Welch, G. Bishop, "An introduction to the Kalman filter," UNC TR 95-041 | cs.unc.edu/~welch/kalman | E6 | VERIFIED | Tuning Q and R |

## D. Simulation, evaluation, standards and regulations

| ID | Citation | URL | Class | Status | Use and findings |
|---|---|---|---|---|---|
| R36 | A. Dosovitskiy et al., "CARLA: An open urban driving simulator," CoRL 2017, PMLR 78:1–16 | proceedings.mlr.press/v78/dosovitskiy17a | E2 | VERIFIED | Simulator citation. The 2017 version is very different from 1.0. |
| R37 | CARLA Leaderboard 2.1, Evaluation and metrics | leaderboard.carla.org/evaluation_v2_1 | E7 | VERIFIED | Driving score DS = RC × IP, with IP = 1/(1 + Σ c_j·n_j); scores are not comparable with 2.0 |
| R38 | CARLA ScenarioRunner | github.com/carla-simulator/scenario_runner | E7 | VERIFIED (repo) | The local CARLA 1.0 install documents branch `ue58-dev` |
| R39 | W. G. Najm, J. D. Smith, M. Yanagisawa, "Pre-crash scenario typology for crash avoidance research," DOT HS 810 767, 2007 | rosap.ntl.bts.gov/view/dot/6281 | E5/E6 | VERIFIED | 37 pre-crash scenarios; used to select scenarios |
| R40 | Euro NCAP AEB Car-to-Car v4.3; LSS v4.3 | cdn.euroncap.com/media/79864, /79865 | E5 | PARTIAL (titles and URLs only; **content not read**) | Templates for the test matrix. CCRs/CCRm/CCRb parameters NOT verified. |
| R41 | ISO 26262-1:2018; ISO 21448:2022; ISO 15622:2018; ISO 11270:2014; ISO 17361:2017 | iso.org | E5 | VERIFIED (title and edition only) | **Cited by title only; no thresholds or claims taken from them** |
| R42 | UN R79 (steering, ACSF); UN R157 (ALKS) | eur-lex.europa.eu/eli/reg/2025/3, /2021/389 | E5 | PARTIAL | Regulatory context only |

## E. CARLA-specific control results

| ID | Citation | URL | Class | Status | Verified findings |
|---|---|---|---|---|---|
| R43 | C. V. Samak, T. V. Samak, S. Kandhasamy, "Proximally optimal predictive control algorithm for path tracking of self-driving cars," AIR 2021, ACM | 10.1145/3478586.3478632; arXiv:2103.13240 | E2 | VERIFIED | Tested in CARLA 0.8.4 at a 50 ms step. Mean cross-track error: PID 0.496 m, Pure Pursuit 0.366 m, Stanley 0.338 m, predictive (POP) 0.176 m. POP latency 3.2 ms. |
| R44 | L. A. Rosero et al., "A software architecture for autonomous vehicles: Team LRM-B entry in the first CARLA AD challenge," arXiv:2010.12598 | arXiv | E6 | VERIFIED | Kinematic MPC; won 3 of 4 tracks in the 2019 CARLA Challenge (abstract) |
| R45 | Y. Zhang et al., "Incorporating recurrent RL into MPC for adaptive control in autonomous driving," arXiv:2301.13313 | arXiv | E6 | VERIFIED (statement) | Says a kinematic bicycle model "cannot be directly adopted" in CARLA because of model mismatch. Supports identifying the vehicle (CTL-01). |
| R46 | J. Pahk et al., "Effects of Sim2Real image translation on LKAS in CARLA," arXiv:2211.12873 | arXiv | E6 | VERIFIED | Nearly identical pipeline (segmentation → BEV → LKA); qualitative only |

## F. Collision metrics

| ID | Citation | URL | Class | Status | Use and findings |
|---|---|---|---|---|---|
| R47 | J. C. Hayward, "Near-miss determination through use of a scale of danger," Highway Research Record 384:24–34, 1972 | trid.trb.org/view/115323 | E3 | VERIFIED (page range partial) | Defines time to collision, TTC = Δx/Δv |
| R48 | R. van der Horst, J. Hogema, "Time-to-collision and collision avoidance systems," ICTCT Workshop 1993, pp. 109–121 | trid.trb.org/view/457270 | E2 | VERIFIED (abstract) | TTC of **4.5–5 s** was most suitable for activating a *warning*, in a driving-simulator study |

## G. Added and verified by the lead architect

| ID | Citation | DOI / URL | Class | Status | Use and findings |
|---|---|---|---|---|---|
| R49 | P. Polack, F. Altché, B. d'Andréa-Novel, A. de La Fortelle, "The kinematic bicycle model: a consistent model for planning feasible trajectories for autonomous vehicles?," IEEE IV 2017 | DOI UNVERIFIED | E2 | PARTIAL | The paper exists (listing and its 2018 follow-up, arXiv:1804.08290). The **0.5 μg lateral-acceleration validity criterion** comes from a secondary review (arXiv:2105.09446), not from the paper itself. |
| R50 | E. C. Kerrigan, J. M. Maciejowski, "Soft constraints and exact penalty functions in model predictive control," UKACC Control 2000, Cambridge | spiral.imperial.ac.uk | E3 | PARTIAL (full text not read) | Exact l1 penalty: the soft-constrained solution equals the hard-constrained one when the penalty exceeds the dual norm of the multiplier. This statement is as reported by citing works. |
| R51 | L. Sha, "Using simplicity to control complexity," IEEE Software 18(4):20–28, 2001 | 10.1109/MS.2001.936213 | E3 | VERIFIED (metadata) | The Simplex runtime-assurance pattern |
| R52 | P. J. Ramadge, W. M. Wonham, "Supervisory control of a class of discrete event processes," SIAM J. Control Optim. 25(1):206–230, 1987 | 10.1137/0325013 | E3 | VERIFIED | Supervisory control theory |
| R53 | W3C, "State Chart XML (SCXML): State machine notation for control abstraction," W3C Recommendation, 1 Sep 2015 | w3.org/TR/2015/REC-scxml-20150901 | E5 | VERIFIED | Statechart semantics reference |

## Evidence-based conclusions used in the design

1. **Kinematic MPC is a sound nominal controller within limits** [R02, R43, R44]. Its error grows with lateral acceleration [R02], so a curvature speed limit is required (CTL-11). LTV or dynamic MPC [R07] is the upgrade path.
2. **Do not assume a smaller dt is better.** In [R02], 200 ms gave lower open-loop error than 100 ms for the kinematic model. The step size Δt_ctrl ∈ {0.05, 0.1} s is an experiment (TDR-03), not a given.
3. **CARLA physics departs from the ideal bicycle model** [R45], so identify the vehicle in CARLA 1.0 (CTL-01).
4. **Use predictive control as the nominal controller and a geometric controller as fallback** [R04, R43]. In CARLA 0.8.4 [R43], Stanley had lower cross-track error than Pure Pursuit (0.338 m vs 0.366 m). Both stay candidates as fallback.
5. **Bound the solve time** [R10, R13, R14].
6. **Inverse perspective mapping assumes a flat road** [R31, R32], hence the pitch-sensitivity analysis and the valid-range limit.
7. **For the supervisor,** statecharts [R19, R53] and Simplex [R51] form the basis; [R52] supplies the formal vocabulary.
8. **For FCW,** 4.5–5 s is evidence-based for *warning* [R48]. Our staged AEB thresholds are **our own engineering values**: they come from braking-capability maths and are not taken from a standard.
9. **Standards and regulations are context only** [R41, R42]. No compliance is claimed (SAF-06).
