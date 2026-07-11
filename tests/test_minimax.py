from algorithms.minimax import check_winner, find_best_move


def test_ai_chooses_immediate_winning_move():
    board = ["O", "O", "", "X", "X", "", "", "", ""]
    result = find_best_move(board)

    assert result["move"] == 2


def test_ai_blocks_immediate_human_win():
    board = ["X", "X", "", "O", "", "", "", "", ""]
    result = find_best_move(board)

    assert result["move"] == 2


def test_ai_never_selects_occupied_cell():
    board = ["X", "O", "X", "", "", "", "", "", ""]
    result = find_best_move(board)

    assert result["move"] not in {0, 1, 2}


def test_winner_detection_works():
    assert check_winner(["X", "X", "X", "", "", "", "", "", ""]) == "X"
    assert check_winner(["O", "", "", "O", "", "", "O", "", ""]) == "O"


def test_draw_detection_works():
    board = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]

    assert check_winner(board) == "Draw"
