"""Regression tests for fixes made to legacy Notebooks/Solutions/utils.py."""

import sys
from pathlib import Path

import numpy as np

SOLUTIONS_DIR = Path(__file__).resolve().parent.parent / "Notebooks" / "Solutions"
if str(SOLUTIONS_DIR) not in sys.path:
    sys.path.insert(0, str(SOLUTIONS_DIR))

import utils  # noqa: E402


def test_is_extreme_boundary_scale_invariant_and_circle():
    # 1. Polygonized unit circle (50 vertices): consecutive edges differ by 7.2 deg < 15 deg -> NOT extreme!
    t = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    pts = np.stack([np.cos(t), np.sin(t)], axis=1)
    edges = np.array([[i, (i + 1) % 50] for i in range(50)])
    em = np.ones((50, 1), dtype=int)
    is_ext, _ = utils.is_extreme_boundary(edges, pts, em, point_index=0)
    assert is_ext is False

    # 2. Fine square corner (h = 1e-6): 90 deg corner MUST still be detected as extreme!
    h = 1e-6
    pts_sq = np.array([[0.0, 0.0], [h, 0.0], [0.0, h]])
    edges_sq = np.array([[0, 1], [0, 2]])
    em_sq = np.ones((2, 1), dtype=int)
    is_ext_sq, _ = utils.is_extreme_boundary(edges_sq, pts_sq, em_sq, point_index=0)
    assert is_ext_sq is True

    # 3. Single boundary edge (does not crash with IndexError on det(V))
    is_ext_1, _ = utils.is_extreme_boundary(np.array([[0, 1]]), pts_sq[:2], np.ones((1, 1), dtype=int), 0)
    assert is_ext_1 is True


def test_fill_stiffness_matrix_no_stray_factor_of_two():
    num_nodes = 3
    NUM = 6 * 3 + 3
    matrix = np.zeros((NUM, NUM))
    b = np.zeros(NUM)
    bf = np.eye(21) * 3.5
    rp = np.ones(21) * 2.0
    elem = np.array([0, 1, 2, 3, 4, 5])
    vm = np.array([[1], [0], [0], [1], [0], [0]])

    utils.fill_stiffness_matrix(matrix, b, bf, rp, elem, vm, num_nodes)
    # Interior vertex 1 value DOF (index 6) should equal 3.5 (NOT 7.0) and b[6] == 2.0 (NOT 4.0)
    assert matrix[6, 6] == 3.5
    assert b[6] == 2.0
    # Boundary vertex 0 value DOF (index 0) and midpoint 3 (index 18) should have diag 1 and rhs 0
    assert matrix[0, 0] == 1.0 and b[0] == 0.0
    assert matrix[18, 18] == 1.0 and b[18] == 0.0
