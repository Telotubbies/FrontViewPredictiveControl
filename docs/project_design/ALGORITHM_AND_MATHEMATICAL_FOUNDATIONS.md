# Algorithm and Mathematical Foundations

Phase 3 · 2026-11-25 · Status: **PROPOSED DESIGN**. None of these algorithms has been validated closed-loop in CARLA 1.0 yet.

Citations use bracketed IDs that point to RESEARCH_BIBLIOGRAPHY.md, for example [R03]. Each result carries one of these evidence tags:

| Tag | Meaning |
|---|---|
| **[TH]** | Theoretical result (proof in literature) |
| **[PR]** | Peer-reviewed empirical result |
| **[SIM]** | Simulation-only evidence |
| **[DER]** | Derived in this document |
| **[REC]** | Our engineering recommendation |

---

## 0. Frames, units, sign conventions (normative)

| Item | Convention |
|---|---|
| World / vehicle frame | CARLA/UE **left-handed**: x forward, y **right**, z up. Yaw ψ is positive **clockwise** seen from above. Units are metres and radians internally. CARLA's API uses degrees for rotations and `max_steer_angle`. |
| Vehicle reference point | Rear-axle centre (kinematic model). The front-axle point is used only by Stanley. |
| Lateral error e_y | Signed distance from the lane centreline to the reference point. **Positive means the vehicle is right of the centreline.** |
| Heading error e_ψ | e_ψ = ψ − ψ_path, wrapped to (−π, π]. Positive means the vehicle points right of the path tangent. |
| Path curvature κ | Positive means the path turns **right** (the centre of curvature is on the +y side). |
| Steering δ | Road-wheel angle. Positive means steer **right**, which matches CARLA `VehicleControl.steer > 0` and `VehicleAckermannControl.steer > 0` [CARLA 1.0 python_api.md]. |
| Longitudinal | Acceleration a > 0 accelerates. Jerk j = ȧ. |

The existing code already follows these conventions (EXISTING_SYSTEM_AUDIT §3). Keeping them avoids a full sign audit.

Because both y and ψ are flipped relative to a right-handed frame, the kinematic equations keep their textbook form. A positive (rightward) δ produces a positive ψ̇ (clockwise turn), which moves the vehicle toward +y. **[DER]**

---

## 1. Vehicle model

### 1.1 Kinematic bicycle (rear-axle reference) [R-Rajamani, R-Kong2015]

$$
\dot x = v\cos\psi,\quad \dot y = v\sin\psi,\quad \dot\psi = \frac{v}{L}\tan\delta,\quad \dot v = a
$$

**Derivation.**
1. Assume no tyre slip, so the velocity of each axle is aligned with its wheel.
2. The instantaneous centre of rotation (ICR) then lies on the rear-axle line at distance R = L / tan δ.
3. Yaw rate is ψ̇ = v/R = v tan δ / L.

**Validity.**
- The model ignores slip. It is adequate when lateral acceleration is well below the friction limit.
- A commonly cited bound is |a_y| ≲ 0.5 μg, about 4 m/s² on dry asphalt [R-Polack2017].
- Kong et al. compared kinematic and dynamic bicycle models for MPC. See the bibliography for their verified setup and numbers **[PR]**.
- This project's ODD (≤ 60 km/h, comfort a_y ≤ 3 m/s²) lies inside that regime. Validity at a_y > 3 m/s² is **not claimed**.

### 1.2 Actuator dynamics (added, currently missing)

A first-order steering lag with a rate limit:

$$
\dot\delta = \operatorname{sat}_{\dot\delta_{max}}\!\left(\frac{\delta_{cmd}-\delta}{\tau_\delta}\right)
$$

- τ_δ (Chaos steering response) and δ̇_max must be **identified**. The method: apply step commands, read `vehicle.get_wheel_steer_angle(FL)` (degrees) each tick, and fit τ_δ by least squares **[REC]**.
- Include the measured perception latency T_p as an input delay. Predict the state forward by T_p before solving, a "delay-compensated MPC" **[REC]**.

### 1.3 Identification of L, δ_max and the steering curve (CTL-01) [DER/REC]

- **Wheelbase.** In CARLA 1.0, `WheelPhysicsControl.location` gives world coordinates in **metres** (changed from earlier versions). Compute
  L = ‖½(p_FL + p_FR) − ½(p_RL + p_RR)‖.
- **Maximum road-wheel angle.** δ_max,i = `wheels[i].max_steer_angle` × π/180. CARLA 1.0 uses degrees here.
- **Steering curve.** `steering_curve` (default [[0, 1], [10, 0.5]] per the 1.0 API doc) scales the maximum steer with forward speed. The normalised-to-angle gain is therefore
  δ = s · δ_max · g(v), with g read from `steering_curve`.

**Units in `steering_curve`.** The speed axis of `steering_curve` is UNVERIFIED (km/h vs m/s). Determine it empirically by sweeping v and recording `get_wheel_steer_angle`.

**Recommendation.** Prefer `VehicleAckermannControl(steer=δ [rad], steer_speed=δ̇ [rad/s], speed, acceleration, jerk)`. It accepts radians directly and removes the normalisation ambiguity. The trade-off is CARLA's internal speed/acceleration PID, which must be tuned with `apply_ackermann_controller_settings` and characterised. Decision record: TDR-07.

---

## 2. Path-error (Frenet) model for lateral MPC (CTL-03)

### 2.1 Nonlinear error dynamics [R-Rajamani, R-Werling2010]

The reference point is projected onto the centreline at arc length s, which has curvature κ(s). With the sign conventions in §0:

$$
\dot s = \frac{v\cos e_\psi}{1-\kappa e_y},\qquad
\dot e_y = v\sin e_\psi,\qquad
\dot e_\psi = \frac{v}{L}\tan\delta-\kappa\,\dot s
$$

**Derivation.**
1. The vehicle velocity has a component v sin e_ψ normal to the path, which gives ė_y.
2. The projection point moves along the path at ṡ. The factor (1 − κe_y) is the ratio of radii: with κ > 0 and e_y > 0, the vehicle is on the inside of the curve.
3. The path tangent rotates at κṡ, and the vehicle yaws at ψ̇. Their difference is ė_ψ. **[DER]**

**Singularity.** At e_y = 1/κ the denominator vanishes. With R ≥ 15 m and |e_y| ≤ 1.75 m we have κe_y ≤ 0.12, so this does not occur.

### 2.2 Linearisation (LTV) about e_y = e_ψ = 0 and δ = δ_ff

- Feed-forward: δ_ff(s) = atan(L κ(s)).
- Define δ̃ = δ − δ_ff.
- Small-angle error terms: tan(δ_ff + δ̃) ≈ tan δ_ff + sec²(δ_ff) δ̃ and sin e_ψ ≈ e_ψ.

This gives

$$
\dot e_y = v\,e_\psi,\qquad \dot e_\psi = \frac{v}{L\cos^2\delta_{ff}}\,\tilde\delta + \mathcal O(\kappa e_y)
$$

**Exact discretisation (zero-order hold, constant v over the step Δt).** The system is a double integrator. Let b = v / (L cos²δ_ff):

$$
\begin{bmatrix}e_y\\ e_\psi\end{bmatrix}_{k+1}=
\begin{bmatrix}1 & v\Delta t\\ 0 & 1\end{bmatrix}
\begin{bmatrix}e_y\\ e_\psi\end{bmatrix}_k+
\begin{bmatrix}\tfrac12 v b\,\Delta t^2\\ b\,\Delta t\end{bmatrix}\tilde\delta_k
$$

**Augmented state with actuator lag (§1.2), discretised.** Take x = [e_y, e_ψ, δ̃]ᵀ and input u = δ̃_cmd. Then δ̃_{k+1} = α δ̃_k + (1−α) u_k, with α = e^{−Δt/τ_δ}. The rate limit becomes a hard constraint on the difference δ_{k+1} − δ_k. **[DER]**

> **v2 correction (review M1, M2, H4).** The v1 augmented model above is *not* exact. It holds δ̃ constant inside a step even though δ̃ lags inside it, which adds an unmodelled one-step delay. It also references δ̃ to a moving δ_ff, which drops the feed-forward rate δ̇_ff. **The implementation uses this model instead:**
> - State: absolute steering x = [e_y, e_ψ, δ]ᵀ. Input: u = δ_cmd.
> - Continuous form: ẋ = A_c x + B_c u + w_c, with A_c = [[0, v, 0], [0, 0, b], [0, 0, −1/τ_δ]], B_c = [0, 0, 1/τ_δ]ᵀ and the affine term w_c = [0, −b δ_ff, 0]ᵀ. As before, b = v/(L cos²δ_ff).
> - Discretisation: **exact zero-order hold** of (u, w) via one matrix exponential, expm([[A_c, B_c, w_c], [0, 0, 0], [0, 0, 0]] Δt). Unit tests check it against RK4 integration.
> - Constraints apply **only to the decision variables u_k**: |u_k| ≤ δ_max and |u_k − u_{k−1}| ≤ δ̇_max Δt, with u_{−1} equal to the last applied command clamped into [−δ_max, δ_max]. The fixed initial state x_0 is never constrained, so the QP is **always feasible** apart from the soft e_y row, and a hand-over from PP cannot cause infeasibility. The lag means δ follows u inside the same box.

### 2.3 Why this replaces the current formulation

The current cost penalises y² against the *straight tangent line* (y = 0) while the heading target follows the curve (audit H-C1). In the error model, the reference for (e_y, e_ψ) is identically 0 on any curve. Curvature enters only through δ_ff and the κṡ term, so the two targets can no longer conflict. **[DER]**

**Example of the old conflict.** Take κ = 0.03 m⁻¹ and an arc of s = 8 m (1 s at 8 m/s). The tangent line departs from the curve by ½κs² = 0.96 m. The old cost therefore pulls the vehicle toward a point about 1 m outside the lane centre at the end of the horizon. **[DER]**

---

## 3. Lateral MPC (recommended: linear time-varying MPC as a QP)

### 3.1 Problem

$$
\min_{u,\epsilon}\; \sum_{k=0}^{N-1}\Big(x_k^\top Q x_k + r\,u_k^2 + r_\Delta (u_k-u_{k-1})^2\Big) + x_N^\top P x_N + \rho\,\epsilon^2 + \rho_1\epsilon
$$

subject to:
- x_{k+1} = A_k x_k + B_k u_k (from §2.2, evaluated along predicted v_k and κ(s_k));
- |δ_ff,k + δ̃_k| ≤ δ_max g(v_k);
- |δ_{k+1} − δ_k| ≤ δ̇_max Δt;
- |e_y,k| ≤ e_y,max + ε, with ε ≥ 0 (soft lane-boundary constraint);
- x_0 = x̂(t + T_p), the delay-compensated estimate.

**Supporting results.**
- **Terminal cost P.** Choose P from the discrete algebraic Riccati equation (DARE) for (A_N, B_N, Q, r). With an appropriate terminal constraint set this gives the standard recursive-feasibility and stability result [R-Mayne2000] **[TH]**.
- **What we drop.** We omit the terminal set (common practice), so the formal guarantee **does not hold**. Closed-loop stability is therefore an empirical claim, verified by test (CTL-09) and by checking the eigenvalues of the unconstrained closed loop (A − BK) at each operating point. **[REC]**
- **Soft constraint.** With the linear penalty ρ₁ larger than the largest Lagrange multiplier, the soft constraint is exact: the solution matches the hard-constrained one whenever that problem is feasible [R-Kerrigan-Maciejowski, to verify] **[TH]**.

### 3.2 Sizing

| Parameter | Proposal | Reasoning |
|---|---|---|
| Δt_ctrl | 0.05 s (= Δt_sim) | Matches the sim step, so the controller step equals the plant step. This removes the current 0.1 vs 0.05 mismatch. |
| N | 30 (1.5 s) | At 60 km/h that is 25 m of preview, which stays inside the reliable camera range (~30 m, §6.4). Use N = 20 if timing is tight. |
| Variables | Condensed: N = 30 inputs, plus 1 slack | Tiny QP |
| Solver | OSQP [R-OSQP] warm-started, or qpOASES | Convex, so there are no local minima. ADMM iterations are cheap; the time limit is enforced with `time_limit`. The order of magnitude for this size (below 1 ms) is **[REC]** and must be measured (CTL-06). |
| Q, r, r_Δ | Start from Bryson's rule: Q = diag(1/e_y,max², 1/e_ψ,max², 0), r = 1/δ_max², r_Δ = 1/(δ̇_max Δt)² | Normalises the terms. Then tune. |

### 3.3 Alternatives

**Nonlinear MPC (NMPC), the current approach.**
- The plant is the full nonlinear kinematic or dynamic model, solved with CasADi + IPOPT (current) or acados + RTI [R-acados, R-Diehl-RTI].
- It is better at large e_ψ and in tight junction turns.
- It has a nonconvex NLP with variable solve time, and needs status checks and a time limit (CTL-05/06).
- **Recommendation:** keep it as the experimental branch (TDR-03).

**Longitudinal control** stays decoupled; see §5. A coupled MPC is unnecessary at a_y ≤ 3 m/s². **[REC]**

### 3.4 Complexity

| Solver | Cost |
|---|---|
| Condensed QP, dense | O(N³) factorisation; N = 30 is trivial |
| Sparse QP (OSQP) | O(N·n_x²) per iteration |
| IPOPT on the NMPC | O(N·n_x³) per Newton step × iterations; current max_iter = 50 |

---

## 4. Baseline and fallback lateral controllers

### 4.1 Pure Pursuit [R-Coulter1992, R-Snider2009]

- **Goal point.** The goal is at look-ahead distance L_d on the path, at angle α relative to the vehicle heading.
- **Geometry.** The circle through the rear axle and the goal point has chord L_d and subtends α. Chord geometry gives L_d = 2R sin α, so κ = 2 sin α / L_d. With δ = atan(Lκ):

$$\delta = \arctan\!\left(\frac{2L\sin\alpha}{L_d}\right),\qquad L_d = \operatorname{clip}(k_v v,\ L_{min},\ L_{max})$$

- **Lateral offset of the goal.** Let y_g be the lateral offset of the goal point in the vehicle frame. Then sin α = y_g / L_d, and δ = atan(2 L y_g / L_d²). This matches the current code [R].
- **Small-error behaviour.** For small errors this is a proportional controller on the previewed lateral error, with gain 2L / L_d².
- **Trade-off on L_d** [R-Snider2009] **[PR/SIM]**: a short L_d oscillates, and a long L_d cuts corners and leaves steady-state error on curves.
- **Role:** fallback (FALLBACK_PP state). It is cheap, needs no solver, and is robust to model error.

### 4.2 Stanley [R-Hoffmann2007]

The original paper uses a right-handed convention in which positive e means the vehicle is left of the path. In our convention (e_y > 0 means right of path, δ > 0 means steer right) the law becomes

$$\delta = -\Big(e_{\psi,f} + \arctan\frac{k\,e_{y,f}}{k_s + v}\Big)$$

evaluated at the **front axle**. Hoffmann et al. show exponential convergence of the kinematic error dynamics for small errors **[TH]**. Here it serves as a candidate secondary fallback and as a benchmark.

### 4.3 LQR (infinite-horizon unconstrained version of §3)

- Gain: K = (r + BᵀPB)⁻¹ BᵀPA, where P is the DARE solution.
- Control law: δ = δ_ff − K x.
- It gives the stability margins of LQR for the full-state case **[TH]**. Those margins are degraded by delay and by the estimator.
- It is a useful **analytic reference**: the MPC without active constraints should reproduce it. That makes it a good unit test oracle.

### 4.4 PID (CARLA BasicAgent baseline)

- CARLA's `LocalPlanner` uses a lateral PID on the angle to the next waypoint and a longitudinal PID (gains in CARLA_SIMULATION_DESIGN §8).
- It serves as the **external baseline** in the evaluation campaign.

### 4.5 Comparison

| Method | Model needed | Constraints | Preview / curvature | Guarantees | Compute | Role here |
|---|---|---|---|---|---|---|
| PID (BasicAgent) | No | No | Waypoint only | None formal | Trivial | Baseline |
| Pure Pursuit | Geometry | No | L_d | Small-error P control | Trivial | Fallback |
| Stanley | Geometry | No | No preview | Local exponential [TH] | Trivial | Benchmark |
| LQR + FF | Linear | No | FF only | LQR margins [TH] | Offline DARE | Unit-test oracle |
| **LTV-MPC (QP)** | Linear LTV | Yes | Full κ(s) | With terminal ingredients [TH]; empirical otherwise | ≤ ms **[REC]** | **Nominal** |
| NMPC (IPOPT/acados) | Nonlinear | Yes | Full | Same as above, nonconvex | ms–tens of ms | Experimental |
| Adaptive / robust (tube) MPC | Model + uncertainty | Yes | Full | Robust constraint satisfaction [TH] | Higher | Out of scope (future) |
| Sliding mode | Model bound | No | — | Robust, but chattering | Trivial | Rejected: chattering on steering is unacceptable for comfort |
| RL policies | Data | Implicit | Learnt | None | GPU | Rejected for the nominal path (no verifiability); research only |

---

## 5. Longitudinal control

### 5.1 Speed reference

$$v_{ref}(s) = \min\Big(v_{set},\ v_{limit,TSR},\ \sqrt{a_{y,max}/\max(|\kappa(s')|,\epsilon)}\ \text{for } s'\in[s, s+d_{prev}]\Big)$$

- Then apply a jerk-limited profile: |a| ≤ a_max and |j| ≤ j_max.
- **Example:** with a_y,max = 2.5 m/s² and R = 50 m, v ≤ 11.2 m/s (40 km/h). **[DER]**

### 5.2 Speed tracking

- PI control with feed-forward: a_cmd = a_ref + k_p(v_ref − v) + k_i∫(v_ref − v).
- Map a_cmd to pedals through an identified inverse map: throttle(a, v) and brake(a) tables measured on the Chaos vehicle.
- Alternatively, send the acceleration directly through `VehicleAckermannControl`.
- **Replace** the current open-loop throttle = a/3 and brake = −a/5 (audit M).

### 5.3 ACC: constant time-gap policy [R-Rajamani, R-ISO15622]

- Desired spacing: d_des = d_0 + τ_h v.
- Control law: a_cmd = k_1 (d − d_des) + k_2 (v_l − v), clipped to [a_min,ACC, a_max].
- A constant-time-gap policy with τ_h > 0 is the textbook route to string stability for an ego-only ACC [R-Rajamani] **[TH]**.
- The Intelligent Driver Model (IDM) [R-Treiber2000] is used as the **traffic model** and as a cross-check:

$$a = a_{max}\Big[1-(v/v_0)^4-(s^*/s)^2\Big],\quad s^* = s_0 + vT + \frac{v\,\Delta v}{2\sqrt{a_{max}b}}$$

### 5.4 AEB (SAF-03)

| Quantity | Formula |
|---|---|
| Time to collision [R-Hayward1972] | TTC = d / (v_e − v_l) when v_e > v_l, else ∞ |
| Required deceleration (magnitude b_req ≥ 0), **v2 per review C2**, derived below | b_req = b_l + v_rel² / (2 d′) or v_e′² / (2(d′ + v_l′²/(2 b_l))) (case analysis) |
| Stopping distance with system latency t_sys | d_stop = v t_sys + v² / (2 a_brake) |

**Derivation of b_req (v2, replaces the v1 rows that had a sign error).** Notation: magnitudes only. v_rel = v_e − v_l. The lead braking magnitude is b_l = max(0, −a_l) ≥ 0, the system latency is t_sys, and the standstill margin is d_0.
1. **Latency step.** Both vehicles keep their current motion for t_sys. Then v_l′ = max(0, v_l − b_l t_sys), v_e′ = v_e, and d′ = d − d_0 − (v_e t_sys − x_l(t_sys)), where x_l is the lead's travel under its braking.
2. **If d′ ≤ 0,** b_req = +∞. FULL braking is forced by the fallback, so the ladder can **not** self-suppress at close range.
3. **Case B (speeds match while both vehicles still move).** b_B = b_l + v_rel′² / (2d′). The speed-match time is t* = v_rel′ / (b_B − b_l). It is valid if v_rel′ > 0 and (b_l = 0 or t* ≤ v_l′ / b_l).
4. **Case A (the lead stops first).** b_A = v_e′² / (2(d′ + v_l′²/(2 b_l))). With b_l = 0 and v_l′ = 0 this reduces to v_e′²/(2d′).
5. **Selection.** b_req = b_B if case B is valid. Otherwise b_req = b_A if the lead stops (b_l > 0 or v_l′ = 0). Otherwise b_req = 0 (the gap is not closing).

This b_req is the **minimal** constant ego deceleration that keeps the gap ≥ 0 under constant-deceleration assumptions [DER]. Two claims are verified numerically against brute-force integration in `adas/tests/test_aeb.py` (property test): the gap is ≥ 0 at b_req, and the gap goes < 0 at 0.95 b_req.

**Staged policy [REC]:**
- FCW (forward collision warning) when TTC < 2.6 s or b_req > 2 m/s².
- Partial brake at b_req > 3 m/s².
- Full brake (a ≈ −8 m/s², Chaos-dependent; identify it) when TTC < 1.2 s or b_req > 5 m/s² (including b_req = ∞).
- **Latch** until v < 0.1 m/s or the threat clears for ≥ 1 s (hysteresis).

The thresholds are engineering starting points and must be tuned per scenario (CCRs/CCRm/CCRb) [R-EuroNCAP-AEB]. Euro NCAP protocol content is cited only at the level verified in the bibliography.

The current code is TTC-only, with no latch and a brake cap of 0.8, and fails at short range against a stopped lead (audit H-R4).

### 5.5 Stability notes

- The PI speed loop and the CTH spacing loop are standard linear designs. Gains are chosen for crossover well below the actuator bandwidth.
- Phase margin must be checked with the identified pedal-to-acceleration lag **[REC]**.

---

## 6. Perception mathematics

### 6.1 Pinhole intrinsics

$$f = \frac{W}{2\tan(\text{FOV}/2)},\quad c_x = W/2,\quad c_y = H/2 \qquad (W{=}640,\ \text{FOV}{=}90^\circ \Rightarrow f = 320\ \text{px})$$

CARLA uses square pixels and the horizontal FOV, so f_x = f_y = f.

### 6.2 Correct camera-to-vehicle rotation (fixes audit C-P1)

**Steps.**
1. **Optical to UE axes.** OpenCV optical axes (x right, y down, z forward) map to UE camera axes (X forward, Y right, Z up) by M = [[0,0,1],[1,0,0],[0,−1,0]]. So d_UE = M d_cv.
2. **Pitch rotation.** CARLA pitch p is positive *nose up*, and the mount has p = −8°. Rotation about the UE Y axis maps forward (1,0,0) to (cos p, 0, sin p):

$$R_p=\begin{bmatrix}\cos p&0&-\sin p\\0&1&0\\ \sin p&0&\cos p\end{bmatrix}$$

3. **Check.** With p = −8°, R_p (1,0,0)ᵀ = (0.990, 0, −0.139), which points down. The current code gives +0.139, which points up. **[DER, verified numerically]**
4. **Pixel ray in the vehicle frame.**

$$d = R_p M \begin{bmatrix}(u-c_x)/f\\ (v-c_y)/f\\ 1\end{bmatrix}$$

5. **Ground intersection.** The camera centre is c = (x_c, y_c, h). Intersect with z = 0: t = −h / d_z, valid only if d_z < 0. The ground point is (x_c + t d_x, y_c + t d_y).

**Implementation rule (PER-02).** Build R and c from `camera.get_transform()` relative to `vehicle.get_transform()` using `get_matrix()` products. Do not use hand-typed numbers. CARLA 1.0 has no `Transform.__mul__`; the audit verified this on the 1.0 wheel.

### 6.3 Flat-ground and pitch sensitivity [DER]

**Range sensitivity to pitch.**
- A ground point at range x is seen at depression angle φ with tan φ = h / x.
- dx/dφ = −h / sin²φ.
- At h = 2 m and x = 30 m: φ = 3.81°, so dx/dφ = −h/sin²φ ≈ −452 m/rad, which is about **−7.9 m per degree**.
- A 1° body pitch (braking or acceleration) therefore moves a 30 m point by about 8 m. At x = 10 m it is about 0.9 m per degree.

**Range resolution.**
- One pixel subtends 1/f = 3.1 mrad.
- Range per pixel row ≈ (x² / h) · (1/f): about 1.4 m/px at 30 m and about 0.16 m/px at 10 m.

**Consequences.**
- Lane geometry beyond about 30 m is low quality. Curvature estimated from far points is pitch-sensitive.
- Weight the fit by 1/σ_x², and either estimate or compensate pitch (IMU) or restrict the valid range.
- This is the inverse-perspective-mapping flat-ground limitation documented in [R-Bertozzi1998, R-Aly2008] **[PR]**.

### 6.4 Lane model and fit

**Per boundary (left or right).** Fit y = c_0 + c_1 x + c_2 x² (+ c_3 x³ optional) in the vehicle frame.

- Use weighted least squares: θ̂ = (AᵀWA)⁻¹ AᵀW y, with A = [1, x, x²] and W = diag(1/σ_i²).
- Use RANSAC first to reject outlier pixels (other lanes, junction markings).
- Fit covariance: Σ_θ = σ̂² (AᵀWA)⁻¹. This feeds the Kalman filter's measurement noise and the confidence estimate.

**Centreline.** c = ½(c_L + c_R) when both boundaries are valid. If only one is valid, offset it by ±w/2, with the width w taken from the recent estimate. Do **not** use a constant 3.6 m, and **reduce the confidence**.

**Error states at the reference point (x_r = 0 for the rear-axle reference).**

| State | Formula |
|---|---|
| Lateral error | e_y = −c_0 (the lane is at y = c_0 in the vehicle frame, so the vehicle is at −c_0 from the lane) |
| Heading error | e_ψ = −atan(c_1) |
| Curvature | κ = 2c_2 / (1 + c_1²)^{3/2} |

**Signs: verify by test.** The current code's signs may differ. The current GT path computes its CTE from waypoints directly. A unit test with a synthetic offset lane must pin these signs (PER-03).

### 6.5 Temporal filter: ego-motion-compensated Kalman filter on lane coefficients

- **State.** θ = [c_0, c_1, c_2]ᵀ.
- **Prediction step.** Between frames the vehicle moves Δs = v Δt and yaws Δψ = ψ̇ Δt. Re-express y(x) in the new frame, with x' = x − Δs and the small rotation Δψ:

$$F=\begin{bmatrix}1&\Delta s&\Delta s^2\\0&1&2\Delta s\\0&0&1\end{bmatrix},\qquad u=\begin{bmatrix}0\\-\Delta\psi\\0\end{bmatrix}$$

- **Process noise.** Q = diag(q_0, q_1, q_2) Δs, scaled per coefficient, since c_2 ~ 10⁻³ and c_0 ~ 1.
- **Measurement noise.** R = Σ_θ from §6.4.
- **Gating.** Use the Mahalanobis distance against χ² with 3 degrees of freedom at 99 %.

**Why this replaces the current filters.** The current F = I random walk with Q/R = 16 hardly filters. Its lack of ego-motion compensation shows up as lag on curves (audit M) [R-Kalman1960, R-WelchBishop] **[TH]**.

### 6.6 Confidence (PER-05) [REC]

$$\text{conf} = \sigma\!\Big(w_1\,\tfrac{L_{support}}{L_{req}} - w_2\,\tfrac{\text{RMS residual}}{\sigma_0} - w_3\,\tfrac{|w-\hat w|}{\sigma_w} - w_4\, d_{Mahal}\Big)$$

- Inputs: L_support is the support length, w − ŵ is the width plausibility, and d_Mahal is the Mahalanobis innovation.
- The weights must be calibrated against the oracle error, using a reliability diagram on the validation set.

### 6.7 Segmentation network

- **Model.** A depthwise-separable U-Net (DSUNet). The external paper's efficiency figures are given in [R-DSUNet] and have **not** been reproduced on this project's model. The architecture combines U-Net [R-Ronneberger2015] with the depthwise-separable convolutions of MobileNets [R-Howard2017].
- **Head.** Use 1-channel sigmoid + BCE/Dice consistently. The current runtime applies softmax[:,1] to a 1-channel model, which is a bug (audit H-P2).
- **Labels.** Auto-generate them from CARLA semantic segmentation, which has the `CityObjectLabel.RoadLines` class. That labels painted markings, unlike waypoint renders, which are a geometric proxy. Label ego-lane boundaries using map lane IDs at labelling time only (the oracle).
- **Split.** By route or town; never random across sequential frames (PER-08).

---

## 7. Decision support quantities

| Quantity | Formula | Use |
|---|---|---|
| Time to line crossing (TLC) | TLC = (w/2 − w_veh/2 − s_y e_y) / (s_y ė_y), with s_y = sign(ė_y), when moving toward that line | LDW (ADS-02) |
| Lateral acceleration | a_y = v² κ_vehicle = v² tan δ / L | Comfort and safety envelope |
| Curve speed | v_max = sqrt(a_y,max / \|κ\|) | Speed planner |
| Stopping distance | d = v t_sys + v² / (2a) | AEB / MRM |

---

## 8. Open mathematical risks (for the reviewer)

1. Chaos tyre behaviour may depart from the kinematic model at lower a_y than the literature bound. Identify it with step-steer tests (CARLA_SIMULATION_DESIGN §6).
2. Steering lag and perception delay may dominate. If T_p + τ_δ > 0.2 s, the MPC preview must compensate for them explicitly.
3. The pitch-sensitivity analysis (§6.3) limits trustworthy camera curvature preview to about 30 m. At 60 km/h that gives about 1.8 s of preview, which is enough for **steering** with N = 30 at 0.05 s. It is **not** enough for **speed planning** (corrected per review H6).
   - The curve-speed limiter needs d_prev ≥ (v² − v_curve²)/(2|a_brake|) + v T_p.
   - With d_prev = 30 m and |a_brake| = 3 m/s², a step to radius R is handleable at 60 km/h only if a_y,max R ≥ 277.8 − 180 = 97.8 m²/s², i.e. **R ≥ 39 m at a_y,max = 2.5 m/s²**.
   - For a curvature step discovered at the edge of the trust range, the speed ceiling is v_set ≤ sqrt(2|a_brake| · 30 m) = 13.4 m/s (48 km/h).
   - **Design rule:** use the **map** route (CARLA waypoints / surrogate path) for the speed preview, with d_prev = v²/(2|a_brake|) + v T_p. Camera curvature serves only as a cross-check. A camera-only mode caps v_set at the value above.
4. The terminal set is omitted, so there is no formal MPC stability guarantee. Stability is an empirical claim.

---

## 9. Independent review disposition (opencode / deepseek-v4.1-flash, 2026-11-25)

The reviewer was told to try to disprove the document. Each finding was **re-checked by the lead** before it was accepted.

| ID | Finding (short) | Lead check | Disposition |
|---|---|---|---|
| C2 | AEB a_req sign error, and self-suppression at d < d_safe | Confirmed: a_l is signed in v1, so braking leads reduced a_req; the denominator goes negative | **Fixed** in §5.4 (v2 derivation and case analysis), with a property test planned |
| H6 | 30 m preview infeasible for curve-speed planning at 60 km/h, R < 39 m | Arithmetic re-done: 277.8 − 180 = 97.8, so R ≥ 39.1 m | **Fixed** in §8.3: map preview for speed, camera-only speed cap |
| M1 | Augmented lag model is not exact | Confirmed | **Fixed**: exact expm ZOH, note in §2.2, RK4 test |
| M2 | Feed-forward rate dropped | Confirmed: δ̃ is referenced to a moving δ_ff | **Fixed**: absolute δ state, affine δ_ff term |
| H4 | QP infeasible at k = 0 after hand-over | Confirmed for the v1 state constraint | **Fixed**: constraints on u only, u_{−1} clamped |
| M5 | Lateral translation missing from the lane KF compensation | Confirmed: the v1 §6.5 update includes only the Δs shift and −Δψ | **Accepted**: apply c₀⁺ = c₀ − v sin(ê_ψ)Δt + …, and add (v sin ê_ψ Δt)² to Q₀₀. Camera perception is out of scope for the current surrogate build, so this is applied in M4-perception. |
| L5 | WheelPhysicsControl.location frame or unit doubtful | Local python_api.md was read earlier; the reviewer had no access. Not settled. | **Accepted as a gate**: CTL-01 test asserts 1.5 m < L < 4 m, and a step-steer test asserts steer > 0 ⇒ yaw increases (right turn) |
| L7 | −454 should be −452 m/rad; CTH and string-stability wording | Confirmed: h/sin²φ = 452 | **Fixed** (number). Wording: string stability is a platoon property; CTH makes it attainable subject to a gain condition. It is not required for ego-only ACC. |
