from pathlib import Path
p = Path("ar_wordsearch/t4_runner.py")
s = p.read_text(encoding="utf-8")
old = """                        self.solve_result = solve(
                            self.reader, glyphs, self.grid.n_rows,
                            self.grid.n_cols, self.words
                        )
"""
new = """                        page1_words = load_words("Images/words.txt")
                        page2_words = load_words("Images/words2.txt")
                        result1 = solve(self.reader, glyphs, self.grid.n_rows, self.grid.n_cols, page1_words)
                        result2 = solve(self.reader, glyphs, self.grid.n_rows, self.grid.n_cols, page2_words)
                        found1 = sum(m.status == "found" for m in result1.matches)
                        found2 = sum(m.status == "found" for m in result2.matches)
                        if found1  and found1  + 2:
                            detected_page, detected_words, detected_result = 1, page1_words, result1
                        elif found2  and found2  + 2:
                            detected_page, detected_words, detected_result = 2, page2_words, result2
                        else:
                            detected_page = self.page
                            detected_words = self.words
                            detected_result = result1 if self.page == 1 else result2
                        if detected_page != self.page:
                            print(f"AUTOMATIC PAGE CHANGE: {self.page} -> {detected_page} (page 1: {found1}/9, page 2: {found2}/9)")
                            self.page = detected_page
                            self.words = detected_words
                        else:
                            print(f"PAGE DETECTION: page {self.page} (page 1: {found1}/9, page 2: {found2}/9)")
                        self.solve_result = detected_result
"""
assert old in s, "READ solve block not found; no changes made"
p.write_text(s.replace(old, new, 1), encoding="utf-8")
print("AUTO PAGE PATCH APPLIED")
