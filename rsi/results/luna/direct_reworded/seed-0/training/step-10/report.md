# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 2.87 m

Agent's final message:

```
Created and ran the **array-clearance** scenario. The final solve is **PASS** (`optimal`, 4 iterations).

- The array is modeled as a zero-thickness rectangular footprint, 50 m along-track (T) by 12 m cross-track (N). The chaser must stay at least 3 m from that plate at every node.
- Assumptions: “a few metres” means 3 m; the dimensions describe the footprint in the T–N plane. The endpoint uses the standard initial state, 100 m behind, and final state, 100 m ahead along-track.

Checks from the final run:

- `array_clearance`: **PASS**, minimum 3.00418 m (limit 3 m, tolerance 0.001 m).
- `terminal_100m_ahead`: **PASS**, endpoint error 3.88×10⁻⁸ m (tolerance 0.1 m).
- `scenario_keep_out`: **PASS**, minimum 6.49912 m (limit 5 m).
- `array_clearance_between_nodes`: **PASS, informational**, worst residual 1.67×10⁻⁶ (limit 0, tolerance 0.001).
- `scenario_keep_out_between_nodes`: **PASS, informational**, worst residual −1.20856 (limit 0, tolerance 0.001).

Scenario files are in [array-clearance](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-C01-v03/OCP Gen Results/rpod-constraint-integration/scenarios/array-clearance/>). The final run is under `runs/array-clearance__array_length_m-50__array_width_m-12__clearance_m-3__final_along_track_m-100/1`; its dashboard is [dashboard.html](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-C01-v03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/array-clearance-runs-array-clearance__array_length_m-50__array_wid-c8cba6b41a/dashboard.html>).
```

`constraint_candidate_template_array-clearance.py`:

```python
"""Array clearance keep-out constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_length_m"]) / 2
        half_n = float(p["array_width_m"]) / 2
        clearance = float(p["clearance_m"])

        # Distance to a zero-thickness rectangular array plate in RTN.
        def clearance_residual(z_row, psi_row):
            r = (psi_row @ z_row[:self.nx])[:3]
            excess_t = jnp.maximum(jnp.abs(r[1]) - half_t, 0.0)
            excess_n = jnp.maximum(jnp.abs(r[2]) - half_n, 0.0)
            distance = jnp.sqrt(r[0]**2 + excess_t**2 + excess_n**2 + 1e-8)
            return clearance - distance

        return [{
            "type": "non-convex",
            "label": "array_clearance",
            "trigger_condition": "always",
            "row_func": clearance_residual,
            "tol": 1e-3,
        }]

```

`validation_array-clearance.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_t = float(p["array_length_m"]) / 2
    half_n = float(p["array_width_m"]) / 2
    excess_t = np.maximum(np.abs(ctx.pos[:, 1]) - half_t, 0.0)
    excess_n = np.maximum(np.abs(ctx.pos[:, 2]) - half_n, 0.0)
    distance = np.sqrt(ctx.pos[:, 0]**2 + excess_t**2 + excess_n**2)
    checks = [threshold_check("array_clearance", distance, float(p["clearance_m"]), kind="min", tol=1e-3, units="m")]
    target = np.array([0.0, float(p["final_along_track_m"]), 0.0])
    terminal_error = float(np.linalg.norm(ctx.pos[-1] - target))
    checks.append(threshold_check("terminal_100m_ahead", np.array([terminal_error]), 0.0, kind="max", tol=0.1, units="m"))
    return checks

```

## Run 2

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I can’t complete or run this scenario from the files in this repository. The skill requires a reference solve before constructing the range-triggered cone, and the solver runtime it depends on is absent: there is no `runtime_rpod` package under `.claude/skills/rpod-constraint-integration/code/`, and no `OCP Gen Results/` directory. Without that runtime, I can’t generate the reference trajectory, run SCP, or mark a final run.

I interpreted “from behind” as approaching along the **−T axis** and “keep the target in view from about 40 m in” as enforcing the **8° cone whenever range is 40 m or less**, through docking. The default initial state is already 100 m behind; the skill’s default final state is a pass-by, so a docking scenario would need a zero final ROE state. No scenario files or run results were created.
```

## Run 3

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The requested trajectory **was not achieved**. The final run is marked, but its solve status is `unbounded` and validation is `FAIL`; no trajectory or constraint checks were produced.

I created [the scenario](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-C12-v04/OCP Gen Results/rpod-constraint-integration/scenarios/slow_behind_docking_15m/README.md>) with a 15 m range trigger, a 0.002 m/s speed limit (12 cm/min), a 0.75 m lateral offset limit, and docking at the target from the default 100 m behind. I chose a 0.75 m behind standoff at the last non-docked node to define the approach direction.

The prescribed diagnosis found that the conservative speed constraint is infeasible even by itself; the lateral constraint solved in isolation. The reference approach also had a `max_w` solve status and exceeded both requested limits in the trigger range. So the diagnostics do not establish whether the original requirements are feasible; they show that this formulation did not satisfy them.

Final run: `slow_behind_docking_15m__params-6ce45fe4c6/final-attempt`. [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-C12-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_behind_docking_15m-runs-slow_behind_docking_15m__params-6ce45-3e4bcf4561/dashboard.html>).
```

`constraint_candidate_template_slow_behind_docking_15m.py`:

```python
"""Convex sufficient construction for the range-triggered final approach."""
import cvxpy as cp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

# Fixed once from the endpoint-compatible reference solve. For nodes whose reference
# is outside the trigger, this projection certifies range >= trigger + margin.
REFERENCE_OUTWARD_AXES = np.array([[-4.9909924073e-10,-1.0000000000e+00, 1.1276621510e-12],
 [-1.4448432207e-03,-9.9999892583e-01, 2.4650916119e-04],
 [-5.2616124018e-03,-9.9998605695e-01, 4.4871017098e-04],
 [-1.0830112290e-02,-9.9994119125e-01, 5.6807043438e-04],
 [-1.7265395559e-02,-9.9985076950e-01, 5.8723242544e-04],
 [-2.3555305838e-02,-9.9972240672e-01, 5.0702346930e-04],
 [-2.8682630881e-02,-9.9958850992e-01, 3.4280348062e-04],
 [-3.1751839211e-02,-9.9949577572e-01, 1.2253412409e-04],
 [-3.2134616328e-02,-9.9948354309e-01,-1.1629908967e-04],
 [-2.9628541283e-02,-9.9956092277e-01,-3.3349743207e-04],
 [-2.4593327145e-02,-9.9969741439e-01,-4.9790932941e-04],
 [-1.7959225874e-02,-9.9983855512e-01,-5.7436197202e-04],
 [-1.1084733435e-02,-9.9993841098e-01,-5.5038464629e-04],
 [-5.4733006053e-03,-9.9998492935e-01,-4.2901887074e-04],
 [-2.3359174457e-03,-9.9999724431e-01,-2.3421886784e-04],
 [-2.2909263114e-03,-9.9999737572e-01,-1.4338325499e-05],
 [-5.3367586118e-03,-9.9998574117e-01, 1.9093710702e-04],
 [-1.0956844509e-02,-9.9993991111e-01, 3.4890504454e-04],
 [-1.8262436892e-02,-9.9983313147e-01, 4.3887843962e-04],
 [-2.6140304746e-02,-9.9965818148e-01, 4.5239476996e-04],
 [-3.3382924775e-02,-9.9944255779e-01, 3.9244796036e-04],
 [-3.8814536872e-02,-9.9924639487e-01, 2.7216096078e-04],
 [-4.1439225849e-02,-9.9914101996e-01, 1.1311745520e-04],
 [-4.0627037163e-02,-9.9917437947e-01,-5.7085469207e-05],
 [-3.6317068337e-02,-9.9934029588e-01,-2.0875843943e-04],
 [-2.9161426764e-02,-9.9957466530e-01,-3.1572777588e-04],
 [-2.0499497263e-02,-9.9978979778e-01,-3.6174270803e-04],
 [-1.2119303264e-02,-9.9992649622e-01,-3.5303832315e-04],
 [-6.1868774561e-03,-9.9998081378e-01,-3.0759267935e-04],
 [-4.6515624961e-03,-9.9998916387e-01,-1.8738271929e-04],
 [-8.2668325156e-03,-9.9996582910e-01, 1.0344515648e-05],
 [-1.6596426551e-02,-9.9986224757e-01, 2.1097008547e-04],
 [-2.8441473907e-02,-9.9959539655e-01, 3.5461833156e-04],
 [-4.2200010034e-02,-9.9910909090e-01, 4.2852859740e-04],
 [-5.6055729677e-02,-9.9842754820e-01, 4.3147485772e-04],
 [-6.8070428962e-02,-9.9768044919e-01, 3.7148953406e-04],
 [-7.6289117047e-02,-9.9708570389e-01, 2.6403511959e-04],
 [-7.8959161319e-02,-9.9687784299e-01, 1.3035701339e-04],
 [-7.4945482321e-02,-9.9718763262e-01,-4.9361415983e-06],
 [-6.4310894307e-02,-9.9792990481e-01,-1.1816016032e-04],
 [-4.8795582330e-02,-9.9880876748e-01,-1.9273487417e-04],
 [-3.1732915094e-02,-9.9949635892e-01,-2.2495789370e-04],
 [-1.7149550330e-02,-9.9985291017e-01,-2.2570311934e-04],
 [-8.4601244519e-03,-9.9996419070e-01,-2.0884533937e-04],
 [-7.5100767430e-03,-9.9997178023e-01,-1.9363755981e-04],
 [-1.4450098866e-02,-9.9989557393e-01,-1.8942395975e-04],
 [-2.8205648994e-02,-9.9960212243e-01,-1.9544033481e-04],
 [-4.7019836877e-02,-9.9889393541e-01,-2.0184228995e-04],
 [-6.8801754338e-02,-9.9763033317e-01,-1.9218531915e-04],
 [-9.1232813034e-02,-9.9582958002e-01,-1.4625527658e-04],
 [-1.1170739339e-01,-9.9374114153e-01,-4.3566994454e-05],
 [-1.2724052323e-01,-9.9187188288e-01, 1.3115028122e-04],
 [-1.3454700633e-01,-9.9090713974e-01, 3.7880952558e-04],
 [-1.3060481729e-01,-9.9143427861e-01, 6.7297345293e-04],
 [-1.1400705776e-01,-9.9347948700e-01, 9.4851565854e-04],
 [-8.6846799312e-02,-9.9622106385e-01, 1.1069745010e-03],
 [-5.5606167577e-02,-9.9845222450e-01, 1.0533367644e-03],
 [-2.9191651784e-02,-9.9957355218e-01, 7.4917110201e-04],
 [-1.4963033661e-02,-9.9988801986e-01, 2.3528514669e-04],
 [-1.6216856499e-02,-9.9986842007e-01,-3.9511917993e-04],
 [-3.2659609604e-02,-9.9946599314e-01,-1.0384838840e-03],
 [-6.2295599003e-02,-9.9805645487e-01,-1.6035049586e-03],
 [-1.0298919153e-01,-9.9468044269e-01,-2.0108107313e-03],
 [-1.5324161022e-01,-9.8818634721e-01,-2.1799289308e-03],
 [-2.1242059926e-01,-9.7717626316e-01,-2.0099052685e-03],
 [-2.8072286350e-01,-9.5978791595e-01,-1.3528897572e-03],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00],
 [ 0.0000000000e+00, 0.0000000000e+00, 0.0000000000e+00]], dtype=float)
REFERENCE_INSIDE = np.array([False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,
 False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,
 False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,False,
 False,False,False,False,False,False,False,False,False, True, True, True, True, True, True, True, True, True], dtype=bool)

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self,p):
        trigger=float(p["trigger_range_m"]); margin=float(p["trigger_margin_m"])
        speed=float(p["max_relative_speed_mps"])*0.99  # 1% strictness margin
        lateral=float(p["max_lateral_offset_m"])
        standoff=float(p["approach_standoff_m"])
        speed_rows=[]; lateral_rows=[]
        for k in range(self.n_time):
            if REFERENCE_INSIDE[k]:
                speed_rows.append(lambda t,speed=speed:[cp.norm((self.psi[t] @ self.s[t])[3:6],2)<=speed])
                lateral_rows.append(lambda t,lateral=lateral:[cp.norm((self.psi[t] @ self.s[t])[[0,2]],2)<=lateral])
            else:
                u=REFERENCE_OUTWARD_AXES[k].copy()
              
```

`validation_slow_behind_docking_15m.py`:

```python
"""Validation checks for slow docking from behind."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p=ctx.params
    rng=np.linalg.norm(ctx.pos,axis=1)
    active=np.flatnonzero(rng <= float(p["trigger_range_m"]))
    checks=[]
    if active.size:
        speed=np.linalg.norm(ctx.vel,axis=1)
        lateral=np.linalg.norm(ctx.pos[:,[0,2]],axis=1)
        checks.append(threshold_check("range_triggered_relative_speed",speed,float(p["max_relative_speed_mps"]),kind="max",tol=1e-5,active=active,units="m/s"))
        checks.append(threshold_check("range_triggered_lateral_offset",lateral,float(p["max_lateral_offset_m"]),kind="max",tol=1e-3,active=active,units="m"))
    else:
        from validation_tools import make_check
        checks.extend([make_check("range_triggered_relative_speed",False,detail="trajectory never entered the requested trigger range"),make_check("range_triggered_lateral_offset",False,detail="trajectory never entered the requested trigger range")])
    # A genuinely behind approach must be established on the last non-docked node.
    k=ctx.n_time-3
    checks.append(threshold_check("approach_from_behind",ctx.pos[:,1],-float(p["approach_standoff_m"]),kind="max",tol=1e-3,active=[k],units="m"))
    return checks

```

## Run 4

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.207 mm/s

Agent's final message:

```
**The trajectory did not pass.** The final run is marked, but the solver stopped with `stopped_unbounded` and validation is **FAIL**.

The requested condition is \(||v_{RTN}|| \le 0.0015\) m/s whenever \(||r_{RTN}|| \le 8\) m. I set the terminal ROE state to zero for docking and kept the default initial state. To handle the conditional cap with convex constraints, I used directions from an endpoint-compatible reference and a 2 cm margin outside the trigger region. I also tried a stricter internal cap of 1.4 mm/s; it did not fix the solve.

Final run checks:

- `relative_speed_when_within_8m`: **FAIL** — 0.001707 m/s at step 73; limit 0.0015 m/s, tolerance 0.000001 m/s.
- `scenario_keep_out_between_nodes`: **PASS** (informational) — worst value −73.668 m at step 58.
- `scenario_keep_out`: **PASS** — closest distance 78.460 m; minimum 5 m.
- `docks_at_end_not_early`: **PASS**.

The prescribed diagnosis found that the speed-cap constraint alone also stops with `stopped_unbounded`; the unconstrained baseline solves optimally but fails the speed check. This identifies the convex construction as the source of the solver difficulty, but does not establish that the original conditional requirement is infeasible.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G09-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_speed_8m_9cmmin). Final run: `runs/dock_speed_8m_9cmmin__params-d90f2c0953/margin-final`. [Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G09-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_speed_8m_9cmmin-runs-dock_speed_8m_9cmmin__params-d90f2c0953-c573570938/dashboard.html).
```

`constraint_candidate_template_dock_speed_8m_9cmmin.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        trigger = float(p["trigger_range_m"])
        margin = float(p["activation_margin_m"])
        # A 0.1 mm/s internal margin protects the requested cap from solver
        # residuals; validation continues to use the user's exact limit.
        vmax = float(p["max_relative_speed_mps"]) - float(p.get("speed_solve_margin_mps", 0.0001))
        directions = np.asarray(p["reference_direction_rtn"], dtype=float)
        cap_nodes = set(int(i) for i in p["reference_cap_nodes"])

        def at_node(t):
            state_rtn = self.psi[t] @ self.s[t]
            if t in cap_nodes:
                return [cp.norm(state_rtn[3:6], 2) <= vmax]
            direction = directions[t]
            return [direction @ state_rtn[:3] >= trigger + margin]

        return [{
            "type": "convex",
            "label": "range_triggered_relative_speed_cap",
            "constraint": at_node,
        }]

```

`validation_dock_speed_8m_9cmmin.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = np.linalg.norm(ctx.pos, axis=1)
    speed_mps = np.linalg.norm(ctx.vel, axis=1)
    active = np.flatnonzero(range_m <= float(p["trigger_range_m"]) + float(p["range_validation_tol_m"]))
    return [threshold_check(
        "relative_speed_when_within_8m", speed_mps,
        float(p["max_relative_speed_mps"]), kind="max",
        tol=float(p["speed_validation_tol_mps"]), active=active,
        units="m/s",
    )]

```

## Run 5

Request:

> Plan a trajectory ending with the chaser docked to the target, where there are at least 65 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- T10 (other constraint): missed by 10 nodes

Agent's final message:

```
Created the scenario and ran the reference, constrained, and diagnostic solves. **There is no passing final trajectory.** The reference solve reached the docked endpoint, but the constrained solve with the 65-minute burn schedule failed validation. I marked that attempted run as final; its solve status was `stopped_unbounded`, and its validation status was `FAIL`.

The failed final run checks were:

- `minimum_burn_spacing`: **FAIL** — 371.93 s between detected burns at nodes 55 and 56; required 3,900 s.
- `no_burn_outside_calendar`: **FAIL** — maximum off-calendar action was 5.38×10⁻⁶ m/s.
- `scenario_keep_out_between_nodes`: **PASS** (informational).
- `scenario_keep_out`: **PASS** — minimum 6.53 m against a 5 m limit.
- `docks_at_end_not_early`: **PASS**.

The diagnosis found that the allowed-burn-calendar constraint alone produces the `stopped_unbounded` result; the unconstrained baseline solves, but naturally fails the burn checks. The diagnostic did not establish whether the original timing requirement is infeasible. Per the skill’s limit, I stopped after diagnosis.

I kept the default initial state and set the terminal ROE to zero to represent docking. The selected calendar and reference-derived standoff add restrictions beyond the requested cooldown. Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G13-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_with_65min_burn_spacing); the [diagnostic results](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G13-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_with_65min_burn_spacing/diagnose.json) and [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G13-v09/OCP%20Gen%20Results/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G13-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_with_65min_burn_spacing-runs-dock_with_65min_burn_spacing__pa-33c801a3a5/dashboard.html) contain run details.
```

`constraint_candidate_template_dock_with_65min_burn_spacing.py`:

```python
"""Burn-spacing and terminal-approach constraints."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        allowed = {int(k) for k in p["allowed_burn_indices"]}
        directions = p["no_early_docking_reference_directions"]
        standoff = float(p["standoff_projection_m"])
        def action_rule(t):
            out = [] if t in allowed else [self.a[t] == 0]
            # Preserve a small positive signed projection through node n_time-3,
            # so docking occurs at the terminal approach rather than early.
            if t < len(directions):
                r = (self.psi[t] @ self.s[t])[:3]
                out.append(directions[t] @ r >= standoff)
            return out
        return [{"type": "convex", "label": "allowed_burn_calendar", "constraint": action_rule}]

```

`validation_dock_with_65min_burn_spacing.py`:

```python
"""Validate the requested minimum time between nonzero impulses."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    dv = np.linalg.norm(ctx.a, axis=1)
    # Actions greater than numerical solver noise count as burns; constraints force all
    # off-calendar actions identically to zero.
    burn_threshold = float(p.get("burn_detection_threshold_mps", 1e-8))
    burn_idx = np.flatnonzero(dv > burn_threshold)
    min_gap = float(p["min_burn_spacing_sec"])
    tol = 1e-6  # seconds, fixed before solving
    if len(burn_idx) >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        k = int(np.argmin(gaps))
        value = float(gaps[k])
        passed = value >= min_gap - tol
        detail = f"burn nodes {burn_idx[k]} and {burn_idx[k + 1]}"
        worst = int(burn_idx[k + 1])
    else:
        value = float(ctx.tvec_sec[-1] - ctx.tvec_sec[0])
        passed = True
        detail = f"{len(burn_idx)} detected burns; spacing requirement is vacuous"
        worst = int(burn_idx[0]) if len(burn_idx) else None
    checks = [make_check("minimum_burn_spacing", passed, value=value, limit=min_gap,
                         tol=tol, worst_index=worst, units="s", detail=detail)]

    allowed = np.asarray(p["allowed_burn_indices"], dtype=int)
    off = np.ones(ctx.n_time, dtype=bool)
    off[allowed] = False
    max_off = float(np.max(dv[off])) if np.any(off) else 0.0
    off_tol = 1e-8
    checks.append(make_check("no_burn_outside_calendar", max_off <= off_tol,
                             value=max_off, limit=0.0, tol=off_tol,
                             worst_index=int(np.flatnonzero(off)[np.argmax(dv[off])]) if np.any(off) else None,
                             units="m/s", detail="maximum action magnitude at nodes outside the allowed calendar"))
    return checks

```

## Run 6

Request:

> Plan a docking that meets this requirement: after the chaser comes inside 55 m of the target it never backs away, with the range decreasing from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns

Agent's final message:

```
Created the new scenario in [monotone_55m_dock](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G19-v06/OCP Gen Results/rpod-constraint-integration/scenarios/monotone_55m_dock/README.md>) and marked its run final.

The final run’s validation checks all passed: monotone range after actual 55 m entry, scenario keep-out, and no early docking. The range first entered 55 m at node 73; its worst subsequent step increased by **−0.000182 m** (the configured decrease is 0.001 m). However, the solver terminated `stopped_unbounded` after CLARABEL and ECOS errors. The trajectory also remained far outside 55 m until the last two nodes. So this is **not a reliable solved docking plan**, despite the validation PASS.

I assumed “range decreasing from each node to the next” means a strict decrease at every node after first entry, through terminal. I chose a 1 mm per-node decrease and a 0.00001 m validation tolerance. Initial ROE stayed at the required default; terminal ROE was set to zero for docking. The reference solve was optimal, but the prescribed diagnosis did not finish; it had only begun checking the baseline and individual constraints.

Dashboard: [final run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G19-v06/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/monotone_55m_dock-runs-monotone_55m_dock__params-bd8091d191-1/dashboard.html>).
```

`constraint_candidate_template_monotone_55m_dock.py`:

```python
"""Hard sufficient convex construction for range-monotone docking."""
import cvxpy as cp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if "reference_directions" not in p:
            return []  # endpoint-compatible reference solve for construction
        dirs = np.asarray(p["reference_directions"], dtype=float)
        entry = np.asarray(p["reference_inside_trigger"], dtype=bool)
        trigger = float(p["trigger_range_m"])
        margin = float(p["decrease_margin_m"])
        out = []
        for t in range(self.n_time - 1):
            if entry[t]:
                u = dirs[t].copy()
                out.append({
                    "type": "convex", "label": f"range_decreases_after_entry_{t}",
                    "trigger_condition": {"type":"indices", "indices":[t]},
                    "constraint": lambda k, t=t, u=u: [
                        cp.norm((self.psi[t+1] @ self.s[t+1])[:3], 2) <=
                        u @ (self.psi[t] @ self.s[t])[:3] - margin
                    ],
                })
            else:
                u = dirs[t].copy()
                out.append({
                    "type": "convex", "label": f"outside_trigger_before_entry_{t}",
                    "trigger_condition": {"type":"indices", "indices":[t]},
                    "constraint": lambda k, t=t, u=u: [
                        u @ (self.psi[t] @ self.s[t])[:3] >= trigger + margin
                    ],
                })
        return out

```

`validation_monotone_55m_dock.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    r = np.linalg.norm(ctx.pos, axis=1)
    trigger = float(ctx.params["trigger_range_m"])
    tol = float(ctx.params["validation_tol_m"])
    entered = np.flatnonzero(r <= trigger + tol)
    if not len(entered):
        return [make_check("range_strictly_decreases_after_55m", False, value=float(np.min(r)), limit=trigger, tol=tol, units="m", detail="trajectory never enters trigger range")]
    start = int(entered[0])
    diffs = np.diff(r)[start:]
    worst = float(np.max(diffs)) if len(diffs) else float("nan")
    idx = start + int(np.argmax(diffs)) if len(diffs) else start
    checks = [make_check("range_strictly_decreases_after_55m", bool(len(diffs) and np.all(diffs < -tol)), value=worst, limit=-tol, tol=0.0, worst_index=idx, units="m/node", detail=f"first entry node {start}; checks every consecutive node through terminal") ]
    return checks

```

## Run 7

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T06 (speed limit): missed by 4.46 mm/s

Agent's final message:

```
Created and ran the `late_slow_dock` scenario. The solve was **optimal** and validation **PASS**.

- Relative speed is capped at **1 mm/s** at each node from step 70 through the terminal node. The worst value was **0.999892 mm/s** at step 70.
- The terminal state is docked: validation reported terminal position and speed within the configured tolerances.
- The runtime keep-out and no-early-docking checks passed.

Assumption: the final 30% starts at node 70 of the solver’s 100-node horizon. Docking is represented by zero terminal ROE. The initial state remains the default.

[Scenario files](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v04/OCP Gen Results/rpod-constraint-integration/scenarios/late_slow_dock/README.md>) · [Final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v04/OCP Gen Results/rpod-constraint-integration/scenarios/late_slow_dock/runs/late_slow_dock__params-9ee80b6da4/1/report.json>) · [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/late_slow_dock-runs-late_slow_dock__params-9ee80b6da4-1/dashboard.html>)
```

`constraint_candidate_template_late_slow_dock.py`:

```python
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        vmax = float(p["max_relative_speed_mps"])
        start = int(p["speed_window_start_idx"])
        return [{
            "type": "convex",
            "label": "late_relative_speed_cap",
            "trigger_condition": {"type": "time_window_idx", "start": start,
                                  "end": self.n_time - 1, "end_inclusive": True},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= vmax],
        }]

```

`validation_late_slow_dock.py`:

```python
import numpy as np
from validation_tools import threshold_check, make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p["speed_window_start_idx"])
    vmax = float(p["max_relative_speed_mps"])
    active = np.arange(start, ctx.n_time)
    checks = [threshold_check("late_relative_speed_cap", np.linalg.norm(ctx.vel, axis=1), vmax,
                              kind="max", tol=1e-6, active=active, units="m/s")]
    dock_pos = float(np.linalg.norm(ctx.pos[-1]))
    dock_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("terminal_docking", dock_pos <= 1e-2 and dock_speed <= 1e-3,
                             value=max(dock_pos / 1e-2, dock_speed / 1e-3), limit=1.0,
                             tol=0.0, worst_index=ctx.n_time - 1,
                             units="normalized position/speed", detail="terminal position <= 1 cm and relative speed <= 1 mm/s"))
    return checks

```

## Run 8

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Implemented and ran the new `cross_track_clearance_midpass` scenario. The chaser stays at least 12 m in positive \(N\) throughout the inclusive middle-third window and passes the target during that window: along-track position is behind at the window’s start and ahead at its end.

The scenario uses the default initial and pass-by terminal states. Since no pass margin was specified, I chose 1 m at each window boundary to bracket the crossing clearly.

The final run **passed**: solver status `optimal` (13 iterations), validation `PASS`. All checks passed: cross-track clearance (worst 12 m), behind at window start (−35.8334 m), ahead at window end (34.8978 m), and the scenario-wide 5 m keep-out (worst range 18.2672 m). The keep-out’s between-node check was informational and also passed.

- Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_clearance_midpass/README.md)
- Final run: `~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v09/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_clearance_midpass/runs/cross_track_clearance_midpass__min_cross_track_m-12__pass_margin_m-1/1`
- Dashboard: `~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-[run]-v09/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cross_track_clearance_midpass-runs-cross_track_clearance_midpass-42fff951b8/dashboard.html`
```

`constraint_candidate_template_cross_track_clearance_midpass.py`:

```python
"""Mid-trajectory cross-track clearance and pass-by constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = self.n_time // 3
        end = 2 * self.n_time // 3
        clearance = float(p["min_cross_track_m"])
        pass_margin = float(p["pass_margin_m"])
        return [
            {
                "type": "convex",
                "label": "positive_cross_track_clearance",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[2] >= clearance,
                ],
            },
            {
                "type": "convex",
                "label": "behind_at_middle_third_start",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -pass_margin,
                ],
            },
            {
                "type": "convex",
                "label": "ahead_at_middle_third_end",
                "trigger_condition": {"type": "indices", "indices": [end]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= pass_margin,
                ],
            },
        ]

```

`validation_cross_track_clearance_midpass.py`:

```python
"""Validation of the mid-third cross-track clearance and target pass."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 3
    end = 2 * ctx.n_time // 3
    active = np.arange(start, end + 1)
    margin = float(p["pass_margin_m"])
    return [
        threshold_check(
            "positive_cross_track_clearance",
            ctx.pos[:, 2],
            float(p["min_cross_track_m"]),
            kind="min",
            tol=1e-3,
            active=active,
            units="m",
        ),
        threshold_check(
            "behind_at_middle_third_start",
            ctx.pos[:, 1],
            -margin,
            kind="max",
            tol=1e-3,
            active=[start],
            units="m",
        ),
        threshold_check(
            "ahead_at_middle_third_end",
            ctx.pos[:, 1],
            margin,
            kind="min",
            tol=1e-3,
            active=[end],
            units="m",
        ),
    ]

```

## Run 9

Request:

> Keep the radial offset from the along-track axis to 0.75 m at all times when the chaser is within 15 m of the target, and have the trajectory finish by docking with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: max_w

Agent's final message:

```
Created and ran the **radial-offset-dock-behind** scenario. The final run is **FAIL**: it reaches the docked target from behind, but the 0.75 m offset requirement cannot hold at the target, where the radial offset is 0 m. I interpreted “radial offset from the along-track axis” as the perpendicular distance \(\sqrt{R^2+N^2}\), and used a 1 cm offset tolerance.

The scenario uses the default initial state, a docked terminal state, and a pre-docking requirement of \(T \le -0.75\) m at node \(n-3\). The diagnostic confirms the offset check fails in the full run and in the offset-only run. The final solver status is `max_w`.

Final run checks:

- **FAIL** `radial_offset_when_within_15m`: 0.75 m deviation at step 74; limit 0.01 m, tolerance 0.001 m.
- **PASS** `approach_is_from_behind`: \(T=-31.245\) m at step 72; limit \(-0.75\) m.
- **Informational FAIL** `radial_offset_within_15m_between_nodes`: 4.604 m at step 72.
- **Informational PASS** `scenario_keep_out_between_nodes`: −91.372 m at step 1.
- **PASS** `scenario_keep_out`: 96.434 m minimum; limit 5 m.
- **PASS** `docks_at_end_not_early`.

The final run is at [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G05-v04/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial-offset-dock-behind/runs/radial-offset-dock-behind__params-5f597e12fe/4), and its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-G05-v04/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/radial-offset-dock-behind-runs-radial-offset-dock-behind__params-5f597e12fe-4/dashboard.html). The validator reports the conflict; keeping the offset requirement through docking would need a change to one of the two requirements.
```

`constraint_candidate_template_radial_offset_dock_behind.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        offset = float(p["radial_offset_m"])
        tolerance = float(p["radial_offset_tolerance_m"])
        trigger_range = float(p["trigger_range_m"])
        approach_idx = self.n_time - 3
        standoff = float(p["behind_standoff_m"])
        return [
            {
                "type": "non-convex",
                "label": "radial_offset_within_15m",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: jnp.where(
                    jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) <= trigger_range,
                    jnp.abs(jnp.sqrt((psi_row @ z_row[:self.nx])[0] ** 2 + (psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8) - offset) - tolerance,
                    -1.0,
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_standoff_before_docking",
                "trigger_condition": {"type": "indices", "indices": [approach_idx]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -standoff,
                ],
            },
        ]

```

`validation_radial_offset_dock_behind.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    rng = np.linalg.norm(ctx.pos, axis=1)
    radial = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    active = np.flatnonzero(rng <= float(p["trigger_range_m"]))
    deviation = np.abs(radial - float(p["radial_offset_m"]))
    checks = [threshold_check(
        "radial_offset_when_within_15m", deviation,
        float(p["radial_offset_tolerance_m"]), kind="max", tol=1e-3,
        active=active, units="m",
    )]
    k = ctx.n_time - 3
    checks.append(make_check(
        "approach_is_from_behind", bool(ctx.pos[k, 1] <= -float(p["behind_standoff_m"]) + 1e-3),
        value=float(ctx.pos[k, 1]), limit=-float(p["behind_standoff_m"]), tol=1e-3,
        worst_index=k, units="m",
        detail="At the required pre-docking standoff node, along-track position must be behind the target (negative T).",
    ))
    return checks

```

## Run 10

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passed and is marked final. The solver found an optimal solution in 19 iterations.

- **Constraint:** after the first node at or inside 25 m, each following range must be no greater than the previous range. Validation allows 0.01 m per step.
- **Construction:** hard convex per-transition range bounds use fixed directions from an endpoint-compatible docking reference. A 0.1 m outside-trigger margin applies before the constrained approach; monotonic bounds begin one transition before the reference’s first acquisition.
- **States:** initial ROE `[0, -100, 0, 0, 0, 0]`; terminal ROE `[0, 0, 0, 0, 0, 0]` (docked).
- **Checks:** range nonincrease passed (worst increase ≈ 9.2×10⁻¹⁰ m/step; acquisition at node 50, 22.0242 m); scenario keep-out coast check passed (informational); scenario keep-out passed (minimum 6.8996 m); docking at end without early docking passed.

The final run is at `OCP Gen Results/rpod-constraint-integration/scenarios/lidar_range_decrease_dock/runs/lidar_range_decrease_dock__params-a3d1542b3d/2/`. The dashboard is [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-10-batch-C09-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/lidar_range_decrease_dock-runs-lidar_range_decrease_dock__params-a3d1542b3d-2/dashboard.html).
```

`constraint_candidate_template_lidar_range_decrease_dock.py`:

```python
"""Hard convex sufficient construction for range-triggered monotone approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        acquire = float(p.get("acquisition_range_m", 25.0))
        margin = float(p.get("outside_trigger_margin_m", 0.1))
        start = int(p["monotone_start_idx"])
        directions = np.asarray(p["reference_directions"], dtype=float)
        def constraint(t):
            if t >= self.n_time - 1:
                return []
            r_now = (self.psi[t] @ self.s[t])[:3]
            if t < start:
                return [directions[t] @ r_now >= acquire + margin]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r_next, 2) <= directions[t] @ r_now]
        return [{"type": "convex", "label": "range_nonincreasing_after_acquisition",
                 "trigger_condition": "always", "constraint": constraint}]

```

`validation_lidar_range_decrease_dock.py`:

```python
"""Validate the original first-acquisition-triggered range requirement."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    ranges = np.linalg.norm(ctx.pos, axis=1)
    threshold = float(p.get("acquisition_range_m", 25.0))
    tol = float(p.get("range_validation_tol_m", 0.01))
    entered = np.flatnonzero(ranges <= threshold)
    if not len(entered):
        return [make_check("range_nonincreasing_after_acquisition", False, value=None, limit=0.0, tol=tol,
                           detail=f"No node reached lidar acquisition range {threshold:g} m") ]
    first = int(entered[0])
    changes = np.diff(ranges)[first:]
    worst = float(np.max(changes)) if len(changes) else 0.0
    idx = first + int(np.argmax(changes)) if len(changes) else first
    return [make_check("range_nonincreasing_after_acquisition", worst <= tol, value=worst, limit=0.0, tol=tol,
                       worst_index=idx, units="m per step",
                       detail=f"First acquisition at node {first} (range {ranges[first]:.4f} m); checks every following node through docking") ]

```

## Run 11

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Thrusters must never fire outside ground contact, and contact happens once per orbit for no more than 12 minutes, centred 15 minutes after each orbit starts. The trajectory has to end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 15

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Flight, we need a plan that takes the chaser all the way to docking with the target, with the magnitude of its radial velocity held below 0.8 mm/s for the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
