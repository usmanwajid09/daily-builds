# hungarian_assignment

Hungarian algorithm (potentials method) for minimum-cost assignment.
Rectangular matrices are supported: every member of the smaller side is
assigned to a distinct member of the larger side. Negative costs allowed.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m hungarian_assignment.demo
~/workspace/db-venv/bin/python -m pytest tests/test_hungarian_assignment.py -q
```

## API
- `hungarian_assignment(cost_matrix)` -> `(assignments, total_cost)`, assignments sorted by row
- `assignment_cost(cost_matrix, assignments)` -> validated total
- `HungarianAssignment(cost_matrix)` with `.assignments` / `.total_cost`
