import cv2
from wordsearch import solve_frame

if __name__ == "__main__":
    result = solve_frame(cv2.imread("data/en_grids/example_1.png"), "data/words/example_words.txt")
    if result["solution"] is None:
        print(result["detection"]["reason"])
    else:
        print(result["solution"]["matrix"])
        for word, value in result["solution"]["words"].items():
            print(word, value["status"], value["matches"])
