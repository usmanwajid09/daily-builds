try:
    from .manacher_palindrome import count_palindromic_substrings, longest_palindromic_substring, manacher_radii
except ImportError:
    from manacher_palindrome import count_palindromic_substrings, longest_palindromic_substring, manacher_radii

if __name__ == "__main__":
    s = "forgeeksskeegfor"
    print(f"s = {s!r}")
    print(f"longest palindromic substring: {longest_palindromic_substring(s)!r}")
    print(f"palindromic substrings (by occurrence): {count_palindromic_substrings(s)}")
    print(f"radii (d1, d2): {manacher_radii(s)}")
