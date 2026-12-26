from wordsearch.evaluation.report import analyze_media

if __name__ == "__main__":
    analyze_media("data/snapshots/1.jpg", "data/words/example_words.txt", reference=[
        "ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
        "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"])
