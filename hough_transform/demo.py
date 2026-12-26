"""Demo: recover two crossing lines from a synthetic edge map."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hough_transform import detect_lines, line_endpoints

def main():
    edges = np.zeros((80, 100), dtype=bool)
    edges[20, 10:90] = True                    # horizontal line y=20
    for t in range(60):
        edges[10+t, 15+t] = True               # diagonal y = x - 5
    lines = detect_lines(edges, threshold=40)
    print(f"detected {len(lines)} lines (expect 2)")
    for rho, theta, votes in lines:
        print(f"  rho={rho:.1f} theta={theta:.0f}deg votes={votes} "
              f"endpoints={line_endpoints(rho, theta, 100, 80)}")

if __name__ == "__main__":
    main()
