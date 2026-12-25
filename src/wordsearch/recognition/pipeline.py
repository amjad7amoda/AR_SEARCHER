from wordsearch.recognition.orientation import solve_orientation


def recognize_board(warped, words, cell=64, free=False):
    rows, cols = (length // cell for length in warped.shape)
    return solve_orientation(warped, rows, cols, cell, words, free)
