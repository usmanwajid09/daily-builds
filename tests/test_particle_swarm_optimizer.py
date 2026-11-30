"""Tests for particle_swarm_optimizer."""

import numpy as np
import pytest

from particle_swarm_optimizer.model import (
    ParticleSwarmOptimizer,
    rastrigin,
    sphere,
)


def test_sphere_and_rastrigin_minima():
    assert sphere([0.0, 0.0]) == pytest.approx(0.0)
    assert sphere([1.0, 2.0, 2.0]) == pytest.approx(9.0)
    assert rastrigin([0.0, 0.0]) == pytest.approx(0.0)
    assert rastrigin([1.0, 0.0]) > 0
    with pytest.raises(ValueError):
        sphere([])
    with pytest.raises(ValueError):
        rastrigin([[1.0]])


def test_pso_minimises_sphere_close_to_zero():
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 3,
                                 n_particles=20, seed=0)
    best_x, best_value = pso.optimize(iterations=100)
    assert best_value < 1e-6
    assert np.linalg.norm(best_x) < 1e-3
    assert len(pso.history) == 101  # initial value + one per iteration


def test_pso_history_never_increases():
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 2,
                                 n_particles=10, seed=2)
    pso.optimize(iterations=50)
    assert np.all(np.diff(pso.history) <= 0)


def test_pso_escapes_rastrigin_local_minima():
    pso = ParticleSwarmOptimizer(rastrigin, bounds=[(-5.12, 5.12)] * 2,
                                 n_particles=40, seed=1)
    _, best_value = pso.optimize(iterations=200)
    assert best_value < 0.01


def test_pso_reproducible_with_seed():
    def run():
        pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 2,
                                     n_particles=10, seed=7)
        return pso.optimize(iterations=20)
    x1, v1 = run()
    x2, v2 = run()
    assert v1 == v2
    assert np.array_equal(x1, x2)


def test_pso_particles_stay_in_bounds():
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5), (0, 10)],
                                 n_particles=15, seed=3)
    pso.initialise()
    for _ in range(30):
        pso.step()
    assert np.all(pso.positions >= [-5, 0])
    assert np.all(pso.positions <= [5, 10])
    assert np.all(np.abs(pso.velocities) <= pso.max_velocity + 1e-12)


def test_pso_step_before_initialise_raises():
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 2)
    with pytest.raises(RuntimeError):
        pso.step()


def test_pso_validation_errors():
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(sphere, bounds=[(5, -5)])
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)], n_particles=0)
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)], inertia=-0.1)
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)], social=-1)
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)], max_velocity=0)
    with pytest.raises(TypeError):
        ParticleSwarmOptimizer("not callable", bounds=[(-5, 5)])
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 2)
    with pytest.raises(ValueError):
        pso.optimize(iterations=0)
    with pytest.raises(ValueError):
        ParticleSwarmOptimizer(lambda x: float("nan"), bounds=[(-5, 5)]).initialise()
