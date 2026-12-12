"""Smallest analytical examples for Q3 (exact enumeration, no randomness).
Setting: two requests, shared budget of S sample-slots (each completed sample costs 1 slot).  Value of n completed samples for a request: V(n).
(1) Non-concave V (plurality vote: second sample cannot change a plurality, V(2)=V(1)): can any price decentralise the joint optimum?
(2) Congestion: per-sample cost depends on total load; concave V; selfish (isolated-price) choice vs joint optimum.
"""
import itertools
# ---- (1) non-concave value, two identical requests, S = 4
V = {0: 0.0, 1: 0.60, 2: 0.60, 3: 0.75, 4: 0.75}
S = 4
joint = max(((V[a] + V[b], (a, b)) for a in range(5) for b in range(5) if a + b <= S))
print("(1) joint optimum:", joint)
for lam in [0.00, 0.03, 0.074, 0.075, 0.076, 0.10, 0.20, 0.61]:
    best = max(V[n] - lam * n for n in range(5)); choices = [n for n in range(5) if abs(V[n] - lam * n - best) < 1e-12]
    print(f"    price {lam:5.3f}: each request's best n in {choices}; demand if both pick the max-n tie-break = {2*max(choices)}, if both min = {2*min(choices)} (supply {S})")
print("    symmetric price-takers: price below 0.075 -> demand 6 > 4 (infeasible); above 0.075 -> demand 2 < 4 (value 1.20 < 1.35). At exactly 0.075 they are indifferent (n=1 or 3) and only an asymmetric split (3,1) clears: needs central coordination.")
# ---- (2) congestion externality with concave V
Vc = {0: 0.0, 1: 0.6, 2: 0.8, 3: 0.9, 4: 0.95}
def deadline_value(a, b, cap=4):
    """samples complete by the deadline only if total load <= cap; otherwise only a fraction complete (processor sharing)."""
    load = a + b
    if load <= cap: return Vc[a] + Vc[b]
    f = cap / load
    # expected completed samples = f*n (rounded down for the toy): value of floor(f*n)
    import math
    return Vc[math.floor(f * a)] + Vc[math.floor(f * b)]
selfish = max(range(5), key=lambda n: Vc[n] - 0.0 * n)   # isolated: requests see no cost, take n=4
joint2 = max(((deadline_value(a, b), (a, b)) for a in range(5) for b in range(5)))
print("\n(2) congestion, concave V, capacity 4 completions by deadline:")
print(f"    isolated choice n={selfish} each -> total value {deadline_value(selfish, selfish):.3f}; joint optimum {joint2}")
print("    The loss is a load externality: each request's extra samples slow the other's. With the right per-sample price (Pigouvian) concave problems decentralise; with non-concave V (case 1) no price does.")
