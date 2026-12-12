"""Dice token + bigram fuzzy matching demo."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sorensen_dice_text.sorensen_dice_text import SorensenDice,dice_coefficient
def main():
    print("token dice:",round(dice_coefficient("the quick brown fox","quick brown dog"),3))
    print("bigram dice (typo):",round(dice_coefficient("recieve","receive",mode="bigram"),3))
    corpus=["machine learning","deep learning","machine vision","cooking recipes"]
    for i,s,d in SorensenDice().fit(corpus).rank("machine learning basics",top_k=3):
        print(f"{s:.3f} [{i}] {d}")
    print("fuzzy best:",SorensenDice(mode="bigram").fit(["receive","deceive","banana"]).best_match("recieve"))
if __name__=="__main__": main()
