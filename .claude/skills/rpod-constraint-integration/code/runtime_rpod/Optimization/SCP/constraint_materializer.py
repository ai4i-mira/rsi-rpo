import cvxpy as cp
import inspect
import jax
import jax.numpy as jnp
import numpy as np


class ConstraintMaterializer:
    def non_convex_constraint_func_setup(self, constraint_info, con_list, x, x_ref_param):
        jac = cp.Parameter((self.n_time, self.nx + self.nu), name=f"jac_{constraint_info['label']}")
        con_value = cp.Parameter((self.n_time,), name=f"con_val_{constraint_info['label']}")
        slack = cp.Variable((self.n_time,), nonneg=True, name=f"slack_{constraint_info['label']}")
        self.non_convex_slack_vars.append(slack)

        linearized_con = con_value + cp.sum(cp.multiply(jac, x - x_ref_param), axis=1)
        con_list += [linearized_con <= slack]
        self.non_convex_constraints.append({
            "label": constraint_info["label"],
            "type": constraint_info["type"],
            "func": constraint_info["func"],
            "jac": constraint_info["jac"],
            "trigger_condition": constraint_info.get("trigger_condition"),
            "inactive_con_value": float(constraint_info.get("inactive_con_value", -1.0)),
            "jac_param": jac,
            "con_value_param": con_value,
            "slack_var": slack,
        })

        return con_list

    def update_non_convex_constraint(self, constraint_info, jac, con_value, ref_z_val):
        jac_val = np.array(constraint_info["jac"](ref_z_val), dtype=np.float32, copy=True)
        con_val = np.array(constraint_info["func"](ref_z_val), dtype=np.float32, copy=True)

        trigger_mask = self._compute_trigger_mask(
            constraint_info.get("trigger_condition", "always"),
            n_rows=con_val.shape[0],
            ref_z_val=ref_z_val,
            use_state_grid=False,
        )
        inactive = ~trigger_mask
        if np.any(inactive):
            jac_val[inactive, :] = 0.0
            con_val[inactive] = constraint_info.get("inactive_con_value", -1.0)

        if jac_val.shape != jac.shape:
            raise ValueError(
                f"jac shape mismatch for {constraint_info['label']}: "
                f"{jac_val.shape} vs {jac.shape}"
            )
        if con_val.shape != con_value.shape:
            raise ValueError(
                f"con_value shape mismatch for {constraint_info['label']}: "
                f"{con_val.shape} vs {con_value.shape}"
            )
        if not np.isfinite(jac_val).all() or not np.isfinite(con_val).all():
            raise ValueError(f"non-finite values in non-convex update for {constraint_info['label']}")

        jac.value = np.asfortranarray(jac_val)
        con_value.value = np.ascontiguousarray(con_val)

        return jac, con_value

    def integrate_constraint_candidates(self, constraint_candidates, con_list, x_expr, x_ref_param, psi_jax):
        for raw_constraint in constraint_candidates:
            constraint_info = self._prepare_constraint_candidate(raw_constraint, psi_jax)
            self._validate_constraint_candidate(constraint_info)
            if constraint_info["type"] == "convex":
                self.convex_constraint_func_setup(constraint_info, con_list)
            elif constraint_info["type"] == "non-convex":
                self.non_convex_constraint_func_setup(
                    constraint_info,
                    con_list,
                    x_expr,
                    x_ref_param,
                )

    def convex_constraint_func_setup(self, constraint_info, con_list):
        constraints = self._materialize_convex_constraints(constraint_info)
        if constraints is None:
            return con_list

        self.convex_constraints.append(constraint_info)
        if len(constraints) == 0:
            return con_list

        con_list.extend(constraints)

        return con_list

    def _prepare_constraint_candidate(self, constraint_info, psi_jax):
        candidate = dict(constraint_info)
        candidate.setdefault("trigger_condition", "always")
        candidate.setdefault("constraint", None)

        if candidate["type"] == "non-convex" and candidate.get("row_func") is not None:
            row_func = candidate["row_func"]
            row_grad = jax.vmap(jax.grad(row_func), in_axes=(0, 0))
            row_eval = jax.vmap(row_func, in_axes=(0, 0))
            candidate["func"] = lambda x, psi=psi_jax, eval_fn=row_eval: np.asarray(
                eval_fn(jnp.asarray(x, dtype=jnp.float32), psi),
                dtype=np.float32,
            )
            candidate["jac"] = lambda x, psi=psi_jax, grad_fn=row_grad: np.asarray(
                grad_fn(jnp.asarray(x, dtype=jnp.float32), psi),
                dtype=np.float32,
            )

        return candidate

    def _validate_constraint_candidate(self, constraint_info):
        required = {"type", "label"}
        missing = required.difference(constraint_info.keys())
        if missing:
            raise ValueError(f"constraint candidate missing fields: {sorted(missing)}")

        ctype = constraint_info["type"]
        if ctype not in ("convex", "non-convex"):
            raise ValueError(f"unknown constraint type: {ctype}")

        label = constraint_info["label"]
        if not isinstance(label, str) or not label:
            raise ValueError("constraint label must be a non-empty string")

        if ctype == "convex":
            if constraint_info.get("constraint") is None:
                raise ValueError(f"convex constraint {label} must provide constraint list")
            return

        has_func_jac = (
            constraint_info.get("func") is not None
            and constraint_info.get("jac") is not None
        )
        has_row_func = constraint_info.get("row_func") is not None
        if not (has_func_jac or has_row_func):
            raise ValueError(
                f"non-convex constraint {label} must provide either func+jac or row_func"
            )

    def _materialize_convex_constraints(self, constraint_info):
        constraint_spec = constraint_info.get("constraint")
        if constraint_spec is None:
            return None

        trigger = constraint_info.get("trigger_condition", "always")

        if callable(constraint_spec):
            mask = self._compute_trigger_mask(
                trigger,
                n_rows=self.n_time,
                ref_z_val=None,
                use_state_grid=True,
            )
            constraints = []
            for t in range(self.n_time):
                if not mask[t]:
                    continue
                c_t = constraint_spec(t)
                if c_t is None:
                    continue
                if isinstance(c_t, (list, tuple)):
                    constraints.extend(c_t)
                else:
                    constraints.append(c_t)
            return constraints

        constraints = list(constraint_spec) if isinstance(constraint_spec, (list, tuple)) else [constraint_spec]
        if len(constraints) == 0:
            return constraints

        mask = self._compute_trigger_mask(
            trigger,
            n_rows=len(constraints),
            ref_z_val=None,
            use_state_grid=True,
        )
        return [c for i, c in enumerate(constraints) if mask[i]]

    def _trigger_context_for_index(self, i, n_rows, ref_z_val=None, use_state_grid=False):
        if hasattr(self, "tvec_sec") and self.tvec_sec is not None and len(self.tvec_sec) > 0:
            tvec = np.asarray(self.tvec_sec, dtype=np.float32)
        else:
            tvec = np.arange(self.n_time, dtype=np.float32)

        if use_state_grid:
            idx = int(np.clip(i, 0, len(tvec) - 1))
        else:
            idx = int(np.clip(i, 0, max(len(tvec) - 2, 0)))

        return {
            "i": i,
            "t": i,
            "time": i,
            "time_idx": i,
            "row_idx": i,
            "time_sec": float(tvec[idx]),
            "n_rows": n_rows,
            "n_time": self.n_time,
            "tvec_sec": tvec,
            "z_ref": ref_z_val,
        }

    def _evaluate_trigger_callable(self, trigger_callable, row_ctx):
        try:
            sig = inspect.signature(trigger_callable)
            kwargs = {
                name: row_ctx[name]
                for name in sig.parameters.keys()
                if name in row_ctx
            }
            return bool(trigger_callable(**kwargs))
        except Exception:
            pass

        for candidate in (row_ctx["t"], row_ctx["time_sec"], row_ctx.get("z_ref"), row_ctx):
            try:
                return bool(trigger_callable(candidate))
            except Exception:
                continue

        try:
            return bool(trigger_callable())
        except Exception as exc:
            raise ValueError(f"Unable to evaluate trigger callable: {exc}") from exc

    def _evaluate_trigger_dict(self, trigger_dict, row_ctx):
        trigger_type = trigger_dict.get("type", "always")
        t = row_ctx["t"]
        time_sec = row_ctx["time_sec"]

        if trigger_type == "always":
            return True
        if trigger_type == "never":
            return False
        if trigger_type == "indices":
            return t in set(trigger_dict.get("indices", []))
        if trigger_type == "time_window_idx":
            start = int(trigger_dict.get("start", 0))
            end = int(trigger_dict.get("end", row_ctx["n_rows"]))
            end_inclusive = bool(trigger_dict.get("end_inclusive", False))
            return (start <= t <= end) if end_inclusive else (start <= t < end)
        if trigger_type == "time_window_sec":
            start = float(trigger_dict.get("start_sec", -np.inf))
            end = float(trigger_dict.get("end_sec", np.inf))
            end_inclusive = bool(trigger_dict.get("end_inclusive", False))
            return (start <= time_sec <= end) if end_inclusive else (start <= time_sec < end)

        raise ValueError(f"Unknown trigger dict type: {trigger_type}")

    def _time_grid_for_trigger_mask(self, n_rows, use_state_grid=False):
        if hasattr(self, "tvec_sec") and self.tvec_sec is not None and len(self.tvec_sec) > 0:
            tvec = np.asarray(self.tvec_sec, dtype=np.float32)
        else:
            tvec = np.arange(self.n_time, dtype=np.float32)

        if use_state_grid:
            return np.asarray(tvec[:n_rows], dtype=np.float32)

        usable = min(n_rows, max(len(tvec) - 1, 0))
        return np.asarray(tvec[:usable], dtype=np.float32)

    def _compute_time_window_sec_mask(self, trigger_dict, n_rows, use_state_grid=False):
        mask = np.zeros((n_rows,), dtype=bool)
        if n_rows <= 0:
            return mask

        time_grid = self._time_grid_for_trigger_mask(n_rows, use_state_grid=use_state_grid)
        if time_grid.size == 0:
            return mask

        start = float(trigger_dict.get("start_sec", -np.inf))
        end = float(trigger_dict.get("end_sec", np.inf))
        end_inclusive = bool(trigger_dict.get("end_inclusive", False))

        exact_mask = (
            (start <= time_grid) & (time_grid <= end)
            if end_inclusive
            else (start <= time_grid) & (time_grid < end)
        )
        mask[: exact_mask.size] = exact_mask
        return mask

    def _compute_trigger_mask(self, trigger_condition, n_rows, ref_z_val=None, use_state_grid=False):
        if n_rows <= 0:
            return np.zeros((0,), dtype=bool)

        if trigger_condition in (None, "always", True):
            return np.ones((n_rows,), dtype=bool)
        if trigger_condition in ("never", False):
            return np.zeros((n_rows,), dtype=bool)
        if isinstance(trigger_condition, dict) and trigger_condition.get("type") == "time_window_sec":
            return self._compute_time_window_sec_mask(
                trigger_condition,
                n_rows,
                use_state_grid=use_state_grid,
            )

        mask = np.zeros((n_rows,), dtype=bool)
        for i in range(n_rows):
            row_ctx = self._trigger_context_for_index(
                i,
                n_rows,
                ref_z_val=ref_z_val,
                use_state_grid=use_state_grid,
            )
            if callable(trigger_condition):
                mask[i] = self._evaluate_trigger_callable(trigger_condition, row_ctx)
            elif isinstance(trigger_condition, dict):
                mask[i] = self._evaluate_trigger_dict(trigger_condition, row_ctx)
            else:
                raise ValueError(
                    f"Unsupported trigger_condition for mask build: {type(trigger_condition)}"
                )

        return mask