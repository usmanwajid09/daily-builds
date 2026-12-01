"""Tests for monte_carlo_tree_search."""

import numpy as np
import pytest

from monte_carlo_tree_search.model import (
    MCTS,
    TicTacToe,
    X,
    O,
    play_game,
    play_match,
)


def test_winner_rows_columns_diagonals():
    assert TicTacToe(board=(X, X, X, O, O, 0, 0, 0, 0)).winner() == X
    assert TicTacToe(board=(O, X, X, O, 0, 0, O, X, 0)).winner() == O
    assert TicTacToe(board=(X, O, O, 0, X, 0, 0, 0, X)).winner() == X
    assert TicTacToe(board=(X, X, O, X, O, 0, O, 0, 0)).winner() == O
    assert TicTacToe().winner() == 0


def test_draw_detection_and_legal_moves():
    board = (X, O, X, X, O, O, O, X, X)
    state = TicTacToe(board=board, player=O)
    assert state.is_terminal() is True
    assert state.is_draw() is True
    assert state.legal_moves() == []
    fresh = TicTacToe()
    assert fresh.legal_moves() == list(range(9))
    assert fresh.is_terminal() is False


def test_move_applies_and_invalid_moves_raise():
    state = TicTacToe()
    nxt = state.move(4)
    assert nxt.board[4] == X
    assert nxt.player == O
    with pytest.raises(ValueError):
        nxt.move(4)  # occupied
    with pytest.raises(ValueError):
        state.move(9)
    finished = TicTacToe(board=(X, X, X, O, O, 0, 0, 0, 0), player=O)
    with pytest.raises(ValueError):
        finished.move(5)  # game already over


def test_invalid_boards_raise():
    with pytest.raises(ValueError):
        TicTacToe(board=(X,) * 8)
    with pytest.raises(ValueError):
        TicTacToe(board=(2,) * 9)
    with pytest.raises(ValueError):
        TicTacToe(board=(O,) * 9)  # O cannot have more moves than X
    with pytest.raises(ValueError):
        TicTacToe(player=0)


def test_mcts_finds_immediate_win():
    mcts = MCTS(seed=0)
    state = TicTacToe(board=(X, X, 0, O, O, 0, 0, 0, 0), player=X)
    assert mcts.best_move(state, simulations=200) == 2


def test_mcts_blocks_opponent_win():
    mcts = MCTS(seed=0)
    state = TicTacToe(board=(O, O, 0, X, 0, 0, 0, X, 0), player=X)
    assert mcts.best_move(state, simulations=200) == 2


def test_mcts_never_loses_to_random():
    wins, draws, losses = play_match(n_games=10, mcts_simulations=500,
                                     mcts_player=X, seed=0)
    assert losses == 0
    assert wins + draws == 10


def test_mcts_validation_and_play_game():
    mcts = MCTS(seed=0)
    with pytest.raises(ValueError):
        mcts.search(TicTacToe(), simulations=0)
    with pytest.raises(ValueError):
        mcts.best_move(TicTacToe(board=(X, X, X, O, O, 0, 0, 0, 0), player=O),
                       simulations=10)
    with pytest.raises(ValueError):
        MCTS(exploration=-1)
    with pytest.raises(ValueError):
        play_match(n_games=0)
    result = play_game(mcts_simulations=200, mcts_player=X, seed=1)
    assert result in (-1, 0, 1)
