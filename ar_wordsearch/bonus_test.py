
import numpy as np


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_end_of_word = True

    def search(self, word: str) -> bool:
        node = self.root
        for char in word:
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_end_of_word

    def starts_with(self, prefix: str) -> bool:
        node = self.root
        for char in prefix:
            if char not in node.children:
                return False
            node = node.children[char]
        return True


class WordSearchSolver:

    DIRECTIONS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    def __init__(self, grid: list[list[str]] | np.ndarray, trie: Trie):

        self.grid = grid.tolist() if isinstance(grid, np.ndarray) else grid
        self.trie = trie

        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows else 0

        self.found_words = []
        self.found_paths: dict[str, list[list[tuple[int, int]]]] = {}
        self.current_path_index: dict[str, int] = {}

    def find_all_words(self):

        # Reset previous search results
        self.found_words.clear()
        self.found_paths.clear()
        self.current_path_index.clear()

        for r in range(self.rows):
            for c in range(self.cols):
                self.dfs(r, c, self.trie.root, [], set())

        for word in self.found_paths:
            self.current_path_index[word] = 0

        return self.found_paths

    def dfs(self, r: int, c: int, node: TrieNode,
            path: list, visited: set):

        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return

        if (r, c) in visited:
            return

        char = self.grid[r][c]

        # Trie pruning
        if char not in node.children:
            return

        next_node = node.children[char]

        path.append((r, c))
        visited.add((r, c))

        if next_node.is_end_of_word:

            word = "".join(self.grid[pr][pc] for pr, pc in path)

            path_copy = list(path)
            paths = self.found_paths.setdefault(word, [])

            # Prevent duplicate paths and reversed palindrome paths
            if path_copy not in paths:
                if word != word[::-1] or path_copy[::-1] not in paths:
                    paths.append(path_copy)

            if word not in self.found_words:
                self.found_words.append(word)

        for dr, dc in self.DIRECTIONS:
            nr, nc = r + dr, c + dc
            self.dfs(nr, nc, next_node, path, visited)

        # Backtracking
        visited.remove((r, c))
        path.pop()

    def cycle_next_path(self, word: str) -> int:

        paths = self.found_paths.get(word)

        if not paths:
            return -1

        next_idx = (
            self.current_path_index.get(word, 0) + 1
        ) % len(paths)

        self.current_path_index[word] = next_idx

        return next_idx

    def get_current_path(self, word: str) -> list:

        paths = self.found_paths.get(word)

        if not paths:
            return []

        idx = self.current_path_index.get(word, 0)

        return paths[idx]

    def get_paths_count(self, word: str) -> int:

        return len(self.found_paths.get(word, []))






# if __name__ == "__main__":
    # word_trie = Trie()
    
    # words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "MATCH", "CORNER", "EDGE", "BLUR", "CAM"]
    # for w in words:
    #     word_trie.insert(w)
        
    # print("--- Testing search() ---")
    # print("Is 'CAMERA' in Trie?", word_trie.search("CAMERA"))  
    # print("Is 'CAM' in Trie?", word_trie.search("CAM"))        
    # print("Is 'CAME' in Trie?", word_trie.search("CAME"))      
    # print("Is 'LENS' in Trie?", word_trie.search("LENS"))      
    
    # print("\n--- Testing starts_with() ---")
    # print("Starts with 'CAM'?", word_trie.starts_with("CAM"))  
    # print("Starts with 'FIL'?", word_trie.starts_with("FIL"))  
    # print("Starts with 'XYZ'?", word_trie.starts_with("XYZ"))  





   
    # test_grid = [
    #     ['O','N','S','M','Q','X'],
    #     ['X', 'Q', 'T','W','B','Z'],
    #     ['S', 'T', 'A','R','P','U'],
    #     ['M','L','R','K','P','V'],
    #     ['O','S','L','T','N','S'],
    #     ['O','T','A','R','W','Y'],
    #     ['N','X','W','W','Y','W']
    # ]

    # test_grid = [
    # ['M','O','O','N','X','Q','W','Z','B','V','C','D','F','G','H','S'],  
    # ['K','O','L','P','E','R','T','Y','U','I','A','S','D','F','G','T'],  
    # ['O','B','N','M','Q','W','E','R','T','Y','U','I','O','P','A','A'],  
    # ['N','V','C','X','Z','B','N','M','Q','W','E','R','T','Y','U','R'],  
    # ['X','Q','W','E','R','T','Y','U','I','O','P','A','S','D','F','G'],  
    # ['Z','B','N','M','Q','W','E','R','T','Y','U','I','O','P','A','S'],  
    # ['C','V','X','Z','B','N','M','Q','W','E','R','T','Y','U','I','O'], 
    # ['D','F','G','H','J','K','L','P','Z','X','C','V','B','N','M','Q'],  
    # ['F','G','H','J','K','L','P','Z','X','C','V','B','N','M','Q','W'],  
    # ['G','H','J','K','L','P','Z','X','C','V','B','N','M','Q','W','E'],  
    # ['H','J','K','L','P','Z','X','C','V','B','N','M','Q','W','E','R'], 
    # ['J','K','L','P','Z','X','C','V','B','N','M','Q','W','E','R','T'],  
    # ['K','L','P','Z','X','C','V','B','N','M','Q','W','E','R','T','S'],  
    # ['L','P','Z','X','C','V','B','N','M','Q','W','E','R','T','Y','T'],  
    # ['P','Z','X','C','V','B','N','M','Q','W','E','R','T','Y','U','A'],  
    # ['Z','X','C','V','B','N','M','Q','W','E','R','T','S','T','A','R'],  
    # ]




    # test_dictionary = ["MOON","STAR"]
    
    # trie = Trie()
    # for word in test_dictionary:
    #     trie.insert(word)

    # solver = WordSearchSolver(grid=test_grid, trie=trie)
    # solver.find_all_words()

    # print("Multi-path test")
    # print("\ngrid:")
    # for i, row in enumerate(test_grid):
    #     print(f"{i}:  {' '.join(row)}")
    
    # print("end of the grid")
    # print(f" dictionary: {test_dictionary}\n")

    # for word in solver.found_words:
    #     paths = solver.found_paths[word]
    #     print(f"\nthe word: {word}")
    #     print(f"number of paths: {len(paths)}")
    #     print("-" * 15)
        
    #     for idx, path in enumerate(paths):
    #         letters = [test_grid[r][c] for r, c in path]
    #         path_str = " → ".join(f"({r},{c})[{ch}]" for (r, c), ch in zip(path, letters))
    #         print(f"path #{idx}: {path_str}")
        
    #     print(f"\n current path (index=0):")
    #     current = solver.get_current_path(word)
    #     letters = [test_grid[r][c] for r, c in current]
    #     print(f"      {current} → {'-'.join(letters)}")

    # print("\n" + "=" * 20)
    # print("test cycle_next_path on word  'STAR':")
    # print("=" * 20)
    
    # word = "STAR"
    # total = solver.get_paths_count(word)
    # for i in range(total + 1):  
    #     new_idx = solver.cycle_next_path(word)
    #     current = solver.get_current_path(word)
    #     letters = [test_grid[r][c] for r, c in current]
    #     print(f"after pressing on 'n': index = {new_idx}, the path is = {current} → {'-'.join(letters)}")