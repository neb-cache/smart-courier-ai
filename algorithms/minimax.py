WINNING_LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]


def check_winner(board):
    for first, second, third in WINNING_LINES:
        if board[first] and board[first] == board[second] == board[third]:
            return board[first]

    if all(cell != "" for cell in board):
        return "Draw"

    return None


def available_moves(board):
    return [index for index, cell in enumerate(board) if cell == ""]


def evaluate_board(board):
    winner = check_winner(board)

    if winner == "O":
        return 10
    if winner == "X":
        return -10
    return 0


def minimax_alpha_beta(board, depth, alpha, beta, is_maximizing, log=None):
    if log is None:
        log = []

    winner = check_winner(board)
    if winner is not None:
        if winner == "O":
            return 10 - depth
        if winner == "X":
            return depth - 10
        return 0

    moves = available_moves(board)

    if is_maximizing:
        best_score = float("-inf")

        for move_position, move in enumerate(moves):
            board[move] = "O"
            score = minimax_alpha_beta(board, depth + 1, alpha, beta, False, log)
            board[move] = ""

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if beta <= alpha:
                for pruned_move in moves[move_position + 1 :]:
                    log.append(
                        {
                            "Depth": depth,
                            "Alpha": alpha,
                            "Beta": beta,
                            "Pruned Move": pruned_move,
                            "Player Type": "MAX",
                            "Reason": "Cutoff reached because beta <= alpha.",
                        }
                    )
                break

        return best_score

    best_score = float("inf")

    for move_position, move in enumerate(moves):
        board[move] = "X"
        score = minimax_alpha_beta(board, depth + 1, alpha, beta, True, log)
        board[move] = ""

        best_score = min(best_score, score)
        beta = min(beta, best_score)

        if beta <= alpha:
            for pruned_move in moves[move_position + 1 :]:
                log.append(
                    {
                        "Depth": depth,
                        "Alpha": alpha,
                        "Beta": beta,
                        "Pruned Move": pruned_move,
                        "Player Type": "MIN",
                        "Reason": "Cutoff reached because beta <= alpha.",
                    }
                )
            break

    return best_score


def find_best_move(board):
    best_score = float("-inf")
    best_move = None
    pruning_log = []

    for move in available_moves(board):
        board[move] = "O"
        score = minimax_alpha_beta(
            board,
            depth=0,
            alpha=float("-inf"),
            beta=float("inf"),
            is_maximizing=False,
            log=pruning_log,
        )
        board[move] = ""

        if score > best_score:
            best_score = score
            best_move = move

    return {
        "move": best_move,
        "score": best_score if best_move is not None else evaluate_board(board),
        "log": pruning_log,
    }
