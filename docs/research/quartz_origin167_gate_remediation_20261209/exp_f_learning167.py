"""OpenSpiel Othello8 external diagnostic for Origin167."""

import numpy as np


def othello8_item(state):
    """Encode a nonterminal OpenSpiel position for the side to move."""
    side = state.current_player()
    if side not in (0, 1) or state.is_terminal():
        raise ValueError("expected an active Othello8 position")
    # The no-argument overload uses the side to move, not absolute colors.
    obs = np.asarray(state.observation_tensor(0), dtype=np.float32).reshape(3, 64)
    legal = state.legal_actions()
    placements = np.zeros(64, dtype=np.float32)
    placements[[action for action in legal if action < 64]] = 1
    player = 1 if side == 0 else -1
    parity = np.full(64, player, dtype=np.float32)
    return {
        "lane": "othello8",
        "player": player,
        "ply": int((obs[1] + obs[2]).sum()) - 4,
        "n_actions": 65,
        "legal": legal,
        "planes": np.concatenate([obs[1 + side], obs[2 - side], placements, parity]),
    }


def evaluate_othello8(game, choose_move, *, pairs=50, seed=167099):
    """Evaluate a policy against a mobility-greedy opponent, swapping colors per seed."""
    if pairs < 50:
        raise ValueError("the Othello8 diagnostic requires at least 100 games")
    outcomes = []
    for pair in range(pairs):
        for policy_side in (0, 1):
            rng = np.random.default_rng([seed, pair])
            state = game.new_initial_state()
            while not state.is_terminal():
                legal = state.legal_actions()
                if len(legal) == 1:
                    move = legal[0]
                elif state.current_player() == policy_side:
                    move = choose_move(othello8_item(state))
                    if move not in legal:
                        raise ValueError(
                            f"policy returned illegal Othello8 action {move}"
                        )
                else:
                    move = max(
                        legal,
                        key=lambda a: (
                            -len(state.child(a).legal_actions()) + rng.uniform(0, 0.25)
                        ),
                    )
                state.apply_action(move)
            outcomes.append(
                {
                    "pair": pair,
                    "side": policy_side,
                    "return": state.returns()[policy_side],
                }
            )
    return {
        "diagnostic_only": True,
        "mathharness_empirical_credit": 0.0,
        "games": outcomes,
    }
