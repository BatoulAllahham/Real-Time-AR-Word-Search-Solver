"""
T3 - Word Search Engine (+ grid orientation).

    load_words(path)              words file -> clean, upper-case, de-duplicated list
    exact_search(letters, w)      exact search in the 8 directions
    tolerant_search(grid, w)      allow 1-2 substitutions, only on uncertain cells
    search_words(grid, words)     exact first, tolerant for the rest -> [WordMatch]
    solve(glyphs, R, C, words)    try the 4 grid rotations, keep the one where the
                                  most words are found (confidence only breaks ties)

Every WordMatch reports its cells in the coordinates of the T2 GridResult
(original, un-rotated grid), so T5 can draw them with `GridResult.cell(r, c)`.

Special cases handled:
  * word not in the grid      -> status "missing" (tolerant search is strict, so it
                                 does not "find" words that are not there)
  * same word twice in file   -> searched once (load_words de-duplicates)
  * word appears twice in grid-> first occurrence in `cells`, the rest in `others`
  * crossing words            -> independent searches, cells may be shared
  * palindrome (LEVEL)        -> found forwards and backwards over the same cells;
                                 counted as ONE occurrence
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .letters import ALPHABET
from .bonus_test import Trie, WordSearchSolver

# direction name -> (d_row, d_col): where the word goes, in the reading orientation
DIRECTIONS = {
    "R": (0, 1), "L": (0, -1), "B": (1, 0), "T": (-1, 0),
    "BR": (1, 1), "TL": (-1, -1), "TR": (-1, 1), "BL": (1, -1),
}

# tolerant search: a cell may be "corrected" to the word's letter only if
#   - the word's letter is in that cell's top-3 candidates, AND
#   - the cell's own confidence is low, AND
#   - the word's letter scored almost as well as the winner.
LOW_CONF = 0.88
MAX_SCORE_GAP = 0.15


@dataclass
class WordMatch:
    word: str
    status: str                       # "found" | "uncertain" | "missing"
    start: tuple | None = None        # (row, col) of first letter, T2 coordinates
    direction: str | None = None      # R/L.... reading orientation
    cells: list = field(default_factory=list)       # [(row, col), ...] first -> last
    others: list = field(default_factory=list)      #  further occurrences
    substitutions: list = field(default_factory=list)  # [((r, c), read, expected)]

    @property
    def found(self):
        return self.status != "missing"

    def __str__(self):
        if not self.found:
            return f"{self.word:<12} missing"
        s = f"{self.word:<12} {self.status:<9} start={self.start} dir={self.direction:<2}"
        if self.others:
            s += f" (+{len(self.others)} more)"
        if self.substitutions:
            s += " subs=" + ", ".join(f"{p}:{a}->{b}" for p, a, b in self.substitutions)
        return s


@dataclass
class SolveResult:
    grid: object                      # LetterGrid in the chosen orientation
    matches: list                     # [WordMatch], same order as the words
    rotation: int                     # chosen k (grid rotated k*90 deg CCW)
    found_per_rotation: dict          # {k: number of exactly found words}


# =========================================================================== #
def load_words(path):
    """One word per line. Upper-case, keep A-Z only, skip blanks/duplicates."""
    words, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = "".join(ch for ch in line.strip().upper() if ch in ALPHABET)
            if len(w) >= 2 and w not in seen:
                seen.add(w)
                words.append(w)
    return words

# كل  مسارات الكلمات يلي ممكن تطلع بطول الكلمة بال8 اتجاهات
# اذا اعطيتا اول حرف بتجيب كل المسارات التي تبدأ فيه، غير هيك بتدور بالغريد كلو
def _paths(shape, length, first=None, letters=None):
    """Straight paths of `length` cells inside the grid: yields (start, dir, cells).
    If `first` is given, only starts whose letter equals it (fast pre-filter)."""
    R, C = shape
    for r in range(R):
        for c in range(C):
            if first is not None and letters[r][c] != first:
                continue
            for name, (dr, dc) in DIRECTIONS.items():
                er, ec = r + dr * (length - 1), c + dc * (length - 1)
                if 0 <= er < R and 0 <= ec < C:
                    yield (r, c), name, [(r + dr * i, c + dc * i) for i in range(length)]

# المطابقة بين الكلمة والاحتمالات الممكنة حرف حرف بدءا من اول حرف بالكلمة
def exact_search(letters, word):
    """Exact search. Returns [(start, dir, cells)], one per distinct set of cells."""
    L = letters.tolist() if isinstance(letters, np.ndarray) else letters
    shape = (len(L), len(L[0]))
    out, seen = [], set()
    for start, name, cells in _paths(shape, len(word), word[0], L):
        if all(L[r][c] == ch for (r, c), ch in zip(cells, word)):
            key = frozenset(cells)          # palindrome: same cells, both directions
            if key not in seen:
                seen.add(key)
                out.append((start, name, cells))
    return out

# ما ببعت اول حرف بالكلمة لانو ممكن كون مخربطة فيه، فببحث بكل شي مسارات طلعتها من طول كلمتي
def tolerant_search(grid, word, max_subs=None):
    """Best path where every mismatch is an uncertain cell whose top-3 holds the
    word's letter (and scored close to the winner). Returns
    (start, dir, cells, subs) or None. Never accepts a substitution on a cell
    the reader is confident about, so absent words stay absent."""
    if max_subs is None:
        max_subs = 1 if len(word) <= 5 else 2
    L, conf = grid.letters.tolist(), grid.conf.tolist()
    cands, scores = grid.cand_letters.tolist(), grid.scores.tolist()
    best, best_key = None, None
    for start, name, cells in _paths(grid.shape, len(word)):
        subs, total = [], 0.0
        for (r, c), ch in zip(cells, word):
            if L[r][c] == ch:
                total += conf[r][c]
                continue
            s = scores[r][c][ALPHABET.index(ch)]
            if (ch not in cands[r][c] or conf[r][c] >= LOW_CONF
                    or conf[r][c] - s > MAX_SCORE_GAP or len(subs) == max_subs):
                break
            subs.append(((r, c), L[r][c], ch))
            total += s
        else:
            key = (-len(subs), total)        # fewest substitutions, then best score
            if best_key is None or key > best_key:
                best, best_key = (start, name, cells, subs), key
    return best


#for the bonus
#هي الدالة بتستقبل شبكة الحروف والكلمات المطلوبة، وبترجع جميع المسارات الممكنة لكل كلمة.
def free_path_search(letters, words):
    trie = Trie()

    for word in words:
        trie.insert(word)

    solver = WordSearchSolver(letters, trie)

    return solver.find_all_words()

# مندور اكزاكت واذا ما لقاها بدور مع شك
def search_words(grid, words, tolerant=True, verbose=False,free_path=False): #added the free_path for the bonus
    """Search every word; cells are converted to T2 (original) coordinates.
    Step 1: exact search. Step 2 (only if step 1 finds nothing): tolerant search.
    verbose=True prints which step decided each word."""
    to_orig = grid.to_original
    matches = []

    #for the bonus
    if free_path:
        all_paths = free_path_search(grid.letters, words)
        for w in words:
            paths = all_paths.get(w, [])

            if paths:
                matches.append(WordMatch(word=w,status="found",start=to_orig(*paths[0][0]),direction="FREE",cells=[to_orig(*p) for p in paths[0]],
                others=[
                    [to_orig(*p) for p in path]
                    for path in paths[1:]]))
            else:
                matches.extend(
                search_words(grid, [w],tolerant=tolerant,
                    verbose=verbose,
                    free_path=False)
            )

        return matches
    #######



    for w in words:
        occ = exact_search(grid.letters, w)                      # step 1: exact
        if occ:
            start, name, cells = occ[0]
            if verbose:
                print(f"{w:<12} exact search: FOUND at {start} dir {name}")
            matches.append(WordMatch(
                w, "found", to_orig(*start), name, [to_orig(*p) for p in cells],
                others=[[to_orig(*p) for p in o[2]] for o in occ[1:]]))
            continue
        hit = tolerant_search(grid, w) if tolerant else None     # step 2: tolerant
        if hit:
            start, name, cells, subs = hit
            if verbose:
                print(f"{w:<12} exact search: not found -> tolerant search: FOUND WITH DOUBT, "
                      + ", ".join(f"cell {p} read {a} but {b} is in its top-3" for p, a, b in subs))
            matches.append(WordMatch(
                w, "uncertain", to_orig(*start), name, [to_orig(*p) for p in cells],
                substitutions=[(to_orig(*p), a, b) for p, a, b in subs]))
        else:
            if verbose:
                print(f"{w:<12} exact search: not found -> tolerant search: not found -> MISSING")
            matches.append(WordMatch(w, "missing"))
    return matches

# اختيار الدوران يلي عنده بحقق اعلى عدد كلمات اكزاكت، بعد اختيار الدوران بشغل البحث
def solve(reader, glyphs, n_rows, n_cols, words, rotations=(0, 1, 2, 3), verbose=False, free_path = False):##added the free_path for the bonus
    """Read the grid in each rotation, pick the one where the most words are
    found exactly (ties -> higher mean confidence), then run the full search."""
    best, best_key, counts = None, None, {}
    grids = reader.read_grid_all(glyphs, n_rows, n_cols)
    for k in rotations:
        g = grids[k]
        # n = sum(1 for w in words if exact_search(g.letters, w))
        #bonus
        if free_path:
            n = len(free_path_search(g.letters, words))
        else:
            n = sum(1 for w in words if exact_search(g.letters, w))
        ######
        counts[k] = n
        key = (n, float(g.conf.mean()))
        if best_key is None or key > best_key:
            best, best_key = g, key
    if verbose:
        print(f"words found exactly per rotation {counts} -> chosen {best.rotation * 90} deg")
    return SolveResult(best, search_words(best, words, verbose=verbose, free_path=free_path), best.rotation, counts)#the bonus
