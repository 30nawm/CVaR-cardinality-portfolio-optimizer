"""
optimizer_milp.py

Efficient MILP formulation for:
 - CVaR minimization (Rockafellar-Uryasev)
 - cardinality constraint (sum z_i <= k)
 - linking w_i <= U * z_i

Design goals:
 - Use gurobipy when available (fast, multi-threaded)
 - Provide warm-start heuristic and time-limit safe solving
 - Optionally accept reduced-scenario returns to cut variables
"""
import numpy as np
import pandas as pd

def _solve_with_gurobi(R, mu, assets, k=10, alpha=0.95, mu_target=None, max_weight=0.3, time_limit=30, MIPFocus=1, threads=4):
    import gurobipy as gp
    from gurobipy import GRB
    T, N = R.shape
    model = gp.Model("cvar_card")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.Threads = threads
    model.Params.MIPFocus = MIPFocus
    # variables
    w = model.addVars(N, lb=0.0, ub=max_weight, name="w")
    z = model.addVars(N, vtype=GRB.BINARY, name="z")
    theta = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name="theta")
    u = model.addVars(T, lb=0.0, name="u")
    # objective: theta + 1/((1-alpha)T) sum u_t
    coeff = 1.0 / ((1.0 - alpha) * T)
    model.setObjective(theta + coeff * gp.quicksum(u[t] for t in range(T)), GRB.MINIMIZE)
    # constraints
    # u_t + r_t'w + theta >= 0  for each scenario t
    # We'll use matrix product: for each t sum_j R[t,j] * w[j]
    for t in range(T):
        expr = gp.quicksum(R[t, j] * w[j] for j in range(N))
        model.addConstr(u[t] + expr + theta >= 0, name=f"cvar_lin_{t}")
    # budget
    model.addConstr(gp.quicksum(w[j] for j in range(N)) == 1, name="budget")
    # cardinality
    model.addConstr(gp.quicksum(z[j] for j in range(N)) <= k, name="card")
    # linking w <= max_weight * z
    for j in range(N):
        model.addConstr(w[j] <= max_weight * z[j], name=f"link_{j}")
    # expected return constraint
    if mu_target is not None:
        model.addConstr(gp.quicksum(mu[j] * w[j] for j in range(N)) >= mu_target, name="mu_target")
    # warm-start: give feasible initial solution using greedy top-k on mean/CVaR heuristic
    # (user may pass in initial candidate via attr)
    # solve
    model.optimize()
    status = model.Status
    if status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        w_out = {assets[j]: w[j].X for j in range(N)}
        z_out = {assets[j]: int(round(z[j].X)) for j in range(N)}
        obj = model.ObjVal
        return {"w": w_out, "z": z_out, "obj": obj, "status": status}
    else:
        return {"status": status}

def _solve_with_pulp(returns_df, k=10, alpha=0.95, mu_target=None, max_weight=0.3, time_limit=60):
    # fallback: pulp implementation (slower). Kept compact for clarity.
    from pulp import LpProblem, LpMinimize, LpVariable, lpSum, PULP_CBC_CMD, value, LpStatus
    assets = list(returns_df.columns)
    T = returns_df.shape[0]
    R = returns_df.values
    mu = returns_df.mean(axis=0).values
    prob = LpProblem("cvar_card", LpMinimize)
    w = {i: LpVariable(f"w_{i}", lowBound=0, upBound=max_weight) for i in assets}
    z = {i: LpVariable(f"z_{i}", cat='Binary') for i in assets}
    theta = LpVariable("theta", lowBound=-10.0, upBound=10.0)
    u = {t: LpVariable(f"u_{t}", lowBound=0) for t in range(T)}
    coeff = 1.0 / ((1.0 - alpha) * T)
    prob += theta + coeff * lpSum([u[t] for t in range(T)])
    for t in range(T):
        prob += u[t] + lpSum([R[t, j] * w[assets[j]] for j in range(len(assets))]) + theta >= 0
    prob += lpSum([w[i] for i in assets]) == 1
    prob += lpSum([z[i] for i in assets]) <= k
    for i in assets:
        prob += w[i] <= max_weight * z[i]
    if mu_target is not None:
        prob += lpSum([mu[j] * w[assets[j]] for j in range(len(assets))]) >= mu_target
    solver = PULP_CBC_CMD(timeLimit=time_limit, msg=False)
    prob.solve(solver)
    status = LpStatus[prob.status]
    w_out = {i: w[i].varValue for i in assets}
    z_out = {i: int(round(z[i].varValue)) for i in assets}
    obj = value(prob.objective)
    return {"w": w_out, "z": z_out, "obj": obj, "status": status}

def solve_cvar_cardinality(returns_df, k=10, alpha=0.95, mu_target=None, max_weight=0.3, time_limit=30, gurobi_params=None):
    """
    Master entry:
     - returns_df : DataFrame T x N (simple returns)
     - try Gurobi first (if installed), then fallback to PuLP
     - gurobi_params: dict of params (TimeLimit, MIPFocus, Threads)
    """
    assets = list(returns_df.columns)
    R = returns_df.values
    mu = returns_df.mean(axis=0).values
    # try gurobi
    try:
        import gurobipy as gp
        params = {"time_limit": time_limit, "MIPFocus": 1, "threads": 4}
        if gurobi_params:
            params.update(gurobi_params)
        return _solve_with_gurobi(R, mu, assets, k=k, alpha=alpha, mu_target=mu_target, max_weight=max_weight,
                                  time_limit=params["time_limit"], MIPFocus=params["MIPFocus"], threads=params["threads"])
    except Exception:
        # fallback
        return _solve_with_pulp(returns_df, k=k, alpha=alpha, mu_target=mu_target, max_weight=max_weight, time_limit=time_limit)
