"""Demo: PAQ context mixer vs order-0 predictor, bits/byte on text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paq_context_mixer.paq_context_mixer import ContextMixer, evaluate


def main():
    text = (b"the quick brown fox jumps over the lazy dog. "
            b"pack my box with five dozen liquor jugs. ") * 40
    result = evaluate(text)
    print(f"text: {result['bytes']} bytes")
    print(f"order-0 only: {result['order0_bits_per_byte']:.3f} bits/byte")
    print(f"PAQ mixer:    {result['mixer_bits_per_byte']:.3f} bits/byte")
    print(f"saving:       {result['saving_bits_per_byte']:.3f} bits/byte")
    print("learned weights (order 0/1/2):",
          [round(w, 3) for w in result["weights"]])

    mixer = ContextMixer()
    mixer.process(b"abababab" * 50)
    print("model predictions for next bit after 'abab...':",
          [round(p, 4) for p in mixer.model_predictions()],
          "mixed:", f"{mixer.predict_bit():.2e}")


if __name__ == "__main__":
    main()
