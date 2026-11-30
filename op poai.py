"""
Sudoku.AI  --  AI Constraint Solver (desktop version of the HTML interface)
===========================================================================
Run in VS Code:   python sudoku_ai_gui.py          (needs only Python 3 + tkinter)

The "Watch AI Solve" button animates a backtracking search that uses:

  1. MRV  (Minimum Remaining Values)  - always expand the empty cell with the
     FEWEST legal values left ("fail-first" heuristic).
  2. Degree heuristic                 - tie-breaker for MRV: among cells with the
     same domain size, pick the one with the most unassigned neighbours.
  3. Forward checking                 - after each placement, remove that value
     from all neighbours' domains; if any neighbour has no value left, prune.
  4. Backtracking (DFS)               - undo a placement and try the next value.

Every technique writes explanatory lines to the log panel under the board.
"""

import random
import time
import tkinter as tk
from tkinter import font as tkfont

# =============================================================================
# 1.  CONSTRAINT-SOLVING CORE  (MRV + Degree + Forward Checking + Backtracking)
# =============================================================================
ALL = 0b1111111110  # bits 1..9 set  -> every digit is initially possible


def build_peers():
    peers = []
    for i in range(81):
        r, c = divmod(i, 9)
        s = set()
        for k in range(9):
            s.add(r * 9 + k)
            s.add(k * 9 + c)
        br, bc = 3 * (r // 3), 3 * (c // 3)
        for rr in range(br, br + 3):
            for cc in range(bc, bc + 3):
                s.add(rr * 9 + cc)
        s.discard(i)
        peers.append(sorted(s))
    return peers


PEERS = build_peers()


def popcount(m):
    return bin(m).count("1")


def values_of(mask):
    return [v for v in range(1, 10) if (mask >> v) & 1]


def pos(i):
    return f"row {i // 9 + 1}, col {i % 9 + 1}"


def init_domains(grid):
    """domain[i] = bitmask of digits still legal in cell i. None if clues clash."""
    doms = [ALL] * 81
    for i, v in enumerate(grid):
        if v:
            doms[i] = 1 << v
    for i, v in enumerate(grid):
        if v:
            for p in PEERS[i]:
                if grid[p] == v:
                    return None
                doms[p] &= ~(1 << v)
                if doms[p] == 0:
                    return None
    return doms


class MRVSolver:
    def __init__(self, record=False, randomize=False, verbose_steps=12):
        self.record = record            # record events for the animation / log
        self.randomize = randomize      # random value order (used to build puzzles)
        self.verbose_steps = verbose_steps
        self.events = []                # ("log", text, strong) | ("try", i, v) | ("undo", i)
        self.stats = {"mrv": 0, "tried": 0, "prunes": 0, "backtracks": 0, "forced": 0}

    def _log(self, text, strong=False):
        if self.record:
            self.events.append(("log", text, strong))

    # ---- MRV + Degree -------------------------------------------------------
    def select_cell(self, doms, assigned):
        best, best_key = None, None
        for i in range(81):
            if assigned[i]:
                continue
            size = popcount(doms[i])
            degree = sum(1 for p in PEERS[i] if not assigned[p])
            key = (size, -degree)                 # smallest domain, then largest degree
            if best_key is None or key < best_key:
                best, best_key = i, key

        n = self.stats["mrv"]
        size = best_key[0]
        if size == 1:
            self.stats["forced"] += 1
        if self.record:
            if n < self.verbose_steps:
                ties = sum(1 for j in range(81)
                           if not assigned[j] and popcount(doms[j]) == size)
                self._log(f"[MRV] Step {n + 1}: chose ({pos(best)}) - only {size} "
                          f"value(s) left: {values_of(doms[best])}")
                if size == 1:
                    self._log("      -> domain size 1: value is FORCED, no guessing needed.")
                if ties > 1:
                    self._log(f"[DEGREE] {ties} cells tied on MRV; picked the one with "
                              f"{-best_key[1]} unassigned neighbours (most constraining).")
            elif n == self.verbose_steps:
                self._log("... further MRV decisions run silently; totals shown at the end ...")
        self.stats["mrv"] += 1
        return best

    # ---- Forward checking ---------------------------------------------------
    @staticmethod
    def forward_check(doms, i, v):
        new = doms[:]
        new[i] = 1 << v
        bit = ~(1 << v)
        for p in PEERS[i]:
            if new[p] >> v & 1:
                new[p] &= bit
                if new[p] == 0:
                    return None, p
        return new, None

    # ---- Search (DFS + backtracking) ---------------------------------------
    def solve(self, grid):
        doms = init_domains(grid)
        if doms is None:
            return None
        assigned = [v != 0 for v in grid]
        final = self._search(doms, assigned)
        if final is None:
            return None
        return [final[i].bit_length() - 1 for i in range(81)]

    def _search(self, doms, assigned):
        if all(assigned):
            return doms
        i = self.select_cell(doms, assigned)
        vals = values_of(doms[i])
        if self.randomize:
            random.shuffle(vals)
        for v in vals:
            self.stats["tried"] += 1
            if self.record:
                self.events.append(("try", i, v))
            new, culprit = self.forward_check(doms, i, v)
            if new is None:
                self.stats["prunes"] += 1
                if self.record:
                    if self.stats["prunes"] <= 3:
                        self._log(f"[FORWARD CHECK] {v} at ({pos(i)}) would leave "
                                  f"({pos(culprit)}) with no legal value -> pruned.")
                    self.events.append(("undo", i))
                continue
            assigned[i] = True
            res = self._search(new, assigned)
            if res is not None:
                return res
            assigned[i] = False
            self.stats["backtracks"] += 1
            if self.record:
                self.events.append(("undo", i))
        return None

    # ---- Count solutions (for unique-puzzle generation) ---------------------
    def count_solutions(self, grid, limit=2):
        doms = init_domains(grid)
        if doms is None:
            return 0
        assigned = [v != 0 for v in grid]
        self.record = False
        return self._count(doms, assigned, limit)

    def _count(self, doms, assigned, limit):
        if all(assigned):
            return 1
        i = self.select_cell(doms, assigned)
        total = 0
        for v in values_of(doms[i]):
            new, _ = self.forward_check(doms, i, v)
            if new is None:
                continue
            assigned[i] = True
            total += self._count(new, assigned, limit - total)
            assigned[i] = False
            if total >= limit:
                break
        return total


def generate_puzzle(clue_target):
    """Random full grid (MRV w/ random order) then remove cells while solution stays unique."""
    empty = [0] * 81
    full = MRVSolver(randomize=True).solve(empty)
    puzzle = full[:]
    cells = list(range(81))
    random.shuffle(cells)
    removed, to_remove = 0, 81 - clue_target
    for i in cells:
        if removed >= to_remove:
            break
        backup = puzzle[i]
        puzzle[i] = 0
        if MRVSolver().count_solutions(puzzle[:], 2) != 1:
            puzzle[i] = backup
        else:
            removed += 1
    return full, puzzle


# =============================================================================
# 2.  UI  (mirrors the HTML interface: same colours, layout and controls)
# =============================================================================
BG = "#FFFFFF"
PANEL2 = "#F6F4FF"
LINE = "#4B2A85"
CYAN = "#5FC9BE"
MAGENTA = "#FF8FB8"
AMBER = "#FFC94D"
TEXT = "#332E45"
DIM = "#9089A6"
FIXED = "#122559"
NUM = "#1B44A6"
ERR_BG, ERR_TX = "#FFD9E1", "#D6335C"
OK_BG, OK_TX = "#D6F5DA", "#2F9E4F"
HINT_BG, HINT_TX = "#FFEBB0", "#8A5E00"
CELL_BG, SEL_BG, PEER_BG, TRY_BG = "#FCFBFF", "#EDE7FF", "#F5F1FF", "#FFE9A8"
SAME_TX = "#3AA79A"
HOVER = "#EDE7FF"

CELL = 58
PAD = 3
BOARD_PX = CELL * 9 + PAD * 2


def pick_font(candidates, fallback):
    available = set(tkfont.families())
    for name in candidates:
        if name in available:
            return name
    return fallback


class FlatButton(tk.Label):
    """Label-based button so colours work the same on Windows, macOS and Linux."""

    def __init__(self, master, text, command, bg, fg, hover=None, border=None, **kw):
        super().__init__(master, text=text, bg=bg, fg=fg, cursor="hand2",
                         highlightthickness=1 if border else 0,
                         highlightbackground=border or bg, **kw)
        self._bg, self._fg, self._hover = bg, fg, hover or bg
        self._cmd, self._enabled = command, True
        self.bind("<Enter>", lambda e: self._enabled and self.config(bg=self._hover))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))
        self.bind("<Button-1>", lambda e: self._enabled and self._cmd())

    def set_colors(self, bg, fg, hover=None):
        self._bg, self._fg = bg, fg
        if hover:
            self._hover = hover
        self.config(bg=bg, fg=fg)

    def set_enabled(self, enabled):
        self._enabled = enabled
        self.config(fg=self._fg if enabled else "#B9B3CC",
                    cursor="hand2" if enabled else "arrow")


class SudokuApp:
    DIFFICULTIES = [("Easy", 42), ("Medium", 34), ("Hard", 28)]  # number of clues

    def __init__(self, root):
        self.root = root
        root.title("Sudoku // AI Constraint Solver")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.sans = pick_font(["Space Grotesk", "Segoe UI", "Helvetica Neue", "Helvetica", "Arial"], "TkDefaultFont")
        self.mono = pick_font(["JetBrains Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"], "TkFixedFont")

        # game state
        self.solution, self.puzzle, self.given = [0] * 81, [0] * 81, [False] * 81
        self.notes, self.history = {}, []
        self.cell_state = [None] * 81
        self.selected = None
        self.notes_mode = False
        self.mistakes = 0
        self.seconds = 0
        self.timer_id = None
        self.won = False
        self.current_diff = 34
        # solver animation state
        self.solving = False
        self.stop_flag = False
        self.trying = {}
        self.anim_id = None

        self.build_ui()
        self.new_game()

    # ------------------------------------------------------------------ layout
    def build_ui(self):
        wrap = tk.Frame(self.root, bg=BG, padx=20, pady=12)
        wrap.pack()

        # header
        header = tk.Frame(wrap, bg=BG)
        header.pack(fill="x", pady=(0, 8))
        title = tk.Frame(header, bg=BG)
        title.pack(side="left", anchor="n")
        big = (self.sans, 28, "bold")
        tk.Label(title, text="Sudoku", font=big, bg=BG, fg=TEXT).pack(side="left")
        tk.Label(title, text=".", font=big, bg=BG, fg=MAGENTA).pack(side="left")
        tk.Label(title, text="AI", font=big, bg=BG, fg=TEXT).pack(side="left")

        stats = tk.Frame(header, bg=BG)
        stats.pack(side="right")
        self.timer_lbl = self._stat(stats, "00:00", "TIME")
        self.mist_lbl = self._stat(stats, "0", "MISTAKES")
        self.filled_lbl = self._stat(stats, "0/81", "FILLED")

        main = tk.Frame(wrap, bg=BG)
        main.pack()

        # ---- left: board card
        card = tk.Frame(main, bg=BG, highlightbackground="#EFEBFA", highlightthickness=1, padx=12, pady=12)
        card.grid(row=0, column=0, sticky="n", padx=(0, 18))

        slot = tk.Frame(card, bg=BG, height=38, width=BOARD_PX)
        slot.pack(fill="x")
        slot.pack_propagate(False)
        self.badge = tk.Label(slot, text="", bg="#FFE3EA", fg=ERR_TX,
                              font=(self.mono, 14, "bold"), padx=14, pady=4,
                              highlightbackground="#FF6B87", highlightthickness=1)

        self.canvas = tk.Canvas(card, width=BOARD_PX, height=BOARD_PX, bg=LINE,
                                highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        row = tk.Frame(card, bg=BG)
        row.pack(fill="x", pady=(10, 0))
        row.columnconfigure(0, weight=2)
        row.columnconfigure(1, weight=1)
        row.columnconfigure(2, weight=1)
        bf = (self.sans, 11, "bold")
        self.solve_btn = FlatButton(row, "▶  Watch AI Solve", self.watch_solve, AMBER, "#5A3B00",
                                    hover="#FFD56E", font=bf, pady=9)
        self.solve_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.stop_btn = FlatButton(row, "Stop", self.stop_solve, BG, TEXT, hover=PANEL2,
                                   border="#D8D1F0", font=bf, pady=9)
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.stop_btn.set_enabled(False)
        self.notes_btn = FlatButton(row, "Notes: Off", self.toggle_notes, BG, TEXT, hover=PANEL2,
                                    border="#D8D1F0", font=bf, pady=9)
        self.notes_btn.grid(row=0, column=2, sticky="ew")

        log_frame = tk.Frame(card, bg=PANEL2, highlightbackground="#E6E0FA", highlightthickness=1)
        log_frame.pack(fill="x", pady=(8, 0))
        self.log_box = tk.Text(log_frame, height=8, width=1, bg=PANEL2, fg="#6B6480", bd=0,
                               font=(self.mono, 9), wrap="word", padx=8, pady=6, state="disabled",
                               highlightthickness=0)
        sb = tk.Scrollbar(log_frame, command=self.log_box.yview)
        self.log_box.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_box.pack(side="left", fill="both", expand=True)
        self.log_box.tag_config("strong", foreground="#C9880F", font=(self.mono, 9, "bold"))
        self.log_box.tag_config("mrv", foreground="#7A3FC4")
        self.log_box.tag_config("fc", foreground="#D6335C")
        self.log_box.tag_config("deg", foreground="#2F9E8F")

        self.msg_lbl = tk.Label(card, text="", bg=BG, font=(self.sans, 10), anchor="w", padx=10, pady=6)
        self.msg_lbl.pack(fill="x", pady=(8, 0))

        # ---- right: sidebar
        side = tk.Frame(main, bg=BG, width=270)
        side.grid(row=0, column=1, sticky="n")

        p1 = self._panel(side)
        icons = tk.Frame(p1, bg=BG)
        icons.pack(fill="x")
        for k, (ic, name, cmd) in enumerate([("↺", "Undo", self.undo),
                                             ("⌫", "Erase", self.erase),
                                             ("💡", "Hint", self.hint)]):
            b = FlatButton(icons, f"{ic}\n{name}", cmd, PANEL2, TEXT, hover=HOVER,
                           border="#E6E0FA", font=(self.sans, 11), pady=8, width=6)
            b.grid(row=0, column=k, padx=3, sticky="ew")
            icons.columnconfigure(k, weight=1)

        p2 = self._panel(side)
        tk.Label(p2, text="DIFFICULTY", bg=BG, fg=DIM, font=(self.sans, 10, "bold")).pack(anchor="w", pady=(0, 8))
        diff = tk.Frame(p2, bg=BG)
        diff.pack(fill="x")
        self.diff_btns = {}
        for k, (name, clues) in enumerate(self.DIFFICULTIES):
            b = FlatButton(diff, name, lambda c=clues: self.set_diff(c), PANEL2, TEXT, hover=HOVER,
                           border="#E6E0FA", font=(self.sans, 10), pady=6)
            b.grid(row=0, column=k, padx=3, sticky="ew")
            diff.columnconfigure(k, weight=1)
            self.diff_btns[clues] = b
        FlatButton(p2, "New Puzzle", self.new_game, CYAN, "#0B3D37", hover="#7DDAD0",
                   font=(self.sans, 11, "bold"), pady=9).pack(fill="x", pady=(12, 8))
        FlatButton(p2, "Check Board", self.check_board, BG, TEXT, hover=PANEL2, border="#D8D1F0",
                   font=(self.sans, 11, "bold"), pady=9).pack(fill="x")

        p3 = self._panel(side)
        tk.Label(p3, text="NUMBERS", bg=BG, fg=DIM, font=(self.sans, 10, "bold")).pack(anchor="w", pady=(0, 8))
        pad = tk.Frame(p3, bg=BG)
        pad.pack()
        for n in range(1, 10):
            r, c = divmod(n - 1, 3)
            FlatButton(pad, str(n), lambda n=n: self.place_number(n), PANEL2, NUM, hover=HOVER,
                       border="#E6E0FA", font=(self.mono, 13, "bold"), width=5, pady=5
                       ).grid(row=r, column=c, padx=3, pady=3)

        tk.Label(wrap, text="Backtracking search + MRV / degree / forward-checking, "
                            "visualized for AI Principles coursework.",
                 bg=BG, fg=DIM, font=(self.sans, 9)).pack(pady=(8, 0))

        self.root.bind("<Key>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_diff_buttons()

    def _stat(self, parent, value, label):
        f = tk.Frame(parent, bg=PANEL2, highlightbackground="#EAE5FB", highlightthickness=1, padx=14, pady=6)
        f.pack(side="left", padx=(10, 0))
        v = tk.Label(f, text=value, bg=PANEL2, fg="#E89A2E", font=(self.mono, 14, "bold"))
        v.pack(anchor="w")
        tk.Label(f, text=label, bg=PANEL2, fg=DIM, font=(self.mono, 8)).pack(anchor="w")
        return v

    def _panel(self, parent):
        p = tk.Frame(parent, bg=BG, highlightbackground="#EFEBFA", highlightthickness=1, padx=12, pady=12, width=270)
        p.pack(fill="x", pady=(0, 10))
        return p

    # ----------------------------------------------------------------- drawing
    def render(self):
        cv = self.canvas
        cv.delete("all")
        sel = self.selected
        sel_val = self.puzzle[sel] if sel is not None else 0
        filled = wrong = 0

        for i in range(81):
            r, c = divmod(i, 9)
            x0, y0 = PAD + c * CELL, PAD + r * CELL
            v = self.puzzle[i]
            bg, fg, bold = CELL_BG, NUM, False

            if v:
                filled += 1
                if v != self.solution[i]:
                    wrong += 1
                if self.given[i]:
                    fg, bold = FIXED, True

            if sel is not None:
                sr, sc = divmod(sel, 9)
                if i == sel:
                    bg = SEL_BG
                elif r == sr or c == sc or (r // 3 == sr // 3 and c // 3 == sc // 3):
                    bg = PEER_BG
                if sel_val and v == sel_val:
                    fg = SAME_TX

            st = self.cell_state[i] if v else None
            if st == "wrong":
                bg, fg, bold = ERR_BG, ERR_TX, True
            elif st == "hint":
                bg, fg, bold = HINT_BG, HINT_TX, True
            elif st == "correct":
                bg, fg, bold = OK_BG, OK_TX, True

            shown = v
            if i in self.trying:                       # AI is "trying" this value
                bg, shown, fg = TRY_BG, self.trying[i], HINT_TX

            cv.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill=bg, outline="")

            if shown:
                cv.create_text(x0 + CELL / 2, y0 + CELL / 2, text=str(shown), fill=fg,
                               font=(self.mono, 20, "bold" if bold else "normal"))
            elif self.notes.get(i):
                for n in self.notes[i]:
                    nr, nc = divmod(n - 1, 3)
                    cv.create_text(x0 + 10 + nc * 19, y0 + 10 + nr * 19, text=str(n), fill=DIM,
                                   font=(self.mono, 8))

        # grid lines: thin between cells, thick between 3x3 blocks
        for k in range(10):
            w = 3 if k % 3 == 0 else 1
            p = PAD + k * CELL
            cv.create_line(PAD, p, PAD + 9 * CELL, p, fill=LINE, width=w)
            cv.create_line(p, PAD, p, PAD + 9 * CELL, fill=LINE, width=w)

        self.filled_lbl.config(text=f"{filled}/81")
        if wrong:
            self.badge.config(text=f"✕ {wrong} wrong")
            self.badge.pack(anchor="w", pady=(0, 4))
        else:
            self.badge.pack_forget()

        if filled == 81 and wrong == 0 and not self.won and not self.solving:
            self.won = True
            self.show_msg("Solved! Nicely done.", "win")
            self.stop_timer()

    # --------------------------------------------------------------- utilities
    def log(self, text, strong=False):
        self.log_box.config(state="normal")
        tag = None
        if text.startswith("[MRV]") or text.startswith("      ->"):
            tag = "mrv"
        elif text.startswith("[FORWARD"):
            tag = "fc"
        elif text.startswith("[DEGREE]"):
            tag = "deg"
        if strong:
            self.log_box.insert("end", "› ", "strong")
        self.log_box.insert("end", text + "\n", tag if tag else ())
        self.log_box.config(state="disabled")
        self.log_box.see("end")

    def clear_log(self):
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.config(state="disabled")

    def show_msg(self, text, kind):
        if not text:
            self.msg_lbl.config(text="", bg=BG)
        elif kind == "win":
            self.msg_lbl.config(text=text, bg=OK_BG, fg=OK_TX)
        else:
            self.msg_lbl.config(text=text, bg=ERR_BG, fg=ERR_TX)

    def start_timer(self):
        self.stop_timer()
        self.seconds = 0
        self.timer_lbl.config(text="00:00")
        self._tick()

    def _tick(self):
        self.timer_id = self.root.after(1000, self._tick_inc)

    def _tick_inc(self):
        self.seconds += 1
        self.timer_lbl.config(text=f"{self.seconds // 60:02d}:{self.seconds % 60:02d}")
        self._tick()

    def stop_timer(self):
        if self.timer_id:
            self.root.after_cancel(self.timer_id)
            self.timer_id = None

    # ----------------------------------------------------------------- actions
    def set_diff(self, clues):
        self.current_diff = clues
        self.update_diff_buttons()

    def update_diff_buttons(self):
        for clues, b in self.diff_btns.items():
            if clues == self.current_diff:
                b.set_colors(MAGENTA, "#5C0F2E", hover=MAGENTA)
                b.config(font=(self.sans, 10, "bold"))
            else:
                b.set_colors(PANEL2, TEXT, hover=HOVER)
                b.config(font=(self.sans, 10))

    def new_game(self):
        self.halt_animation()
        self.show_msg("", "")
        self.mistakes, self.history, self.notes = 0, [], {}
        self.selected, self.won = None, False
        self.cell_state = [None] * 81
        self.trying = {}
        self.mist_lbl.config(text="0")
        self.solution, self.puzzle = generate_puzzle(self.current_diff)
        self.given = [v != 0 for v in self.puzzle]
        self.clear_log()
        self.log(f"Generated a new puzzle with {sum(self.given)} clues.", True)
        self.log('Press "Watch AI Solve" to run the MRV search agent.')
        self.render()
        self.start_timer()

    def on_click(self, e):
        if self.solving:
            return
        c, r = (e.x - PAD) // CELL, (e.y - PAD) // CELL
        if 0 <= r < 9 and 0 <= c < 9:
            self.selected = r * 9 + c
            self.render()

    def on_key(self, e):
        if self.solving:
            return
        if e.keysym in ("Up", "Down", "Left", "Right"):
            if self.selected is None:
                self.selected = 40
            r, c = divmod(self.selected, 9)
            dr, dc = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}[e.keysym]
            self.selected = ((r + dr) % 9) * 9 + (c + dc) % 9
            self.render()
        elif e.char and e.char in "123456789":
            self.place_number(int(e.char))
        elif e.keysym in ("BackSpace", "Delete") or e.char == "0":
            self.erase()

    def toggle_notes(self):
        self.notes_mode = not self.notes_mode
        self.notes_btn.config(text="Notes: " + ("On" if self.notes_mode else "Off"))

    def place_number(self, n):
        if self.selected is None or self.solving:
            return
        i = self.selected
        if self.given[i]:
            return
        if self.notes_mode:
            s = self.notes.setdefault(i, set())
            s.symmetric_difference_update({n})
            self.render()
            return
        self.history.append((i, self.puzzle[i], self.cell_state[i]))
        self.puzzle[i] = n
        self.notes.pop(i, None)
        if n == self.solution[i]:
            self.cell_state[i] = "correct"
        else:
            self.cell_state[i] = "wrong"
            self.mistakes += 1
            self.mist_lbl.config(text=str(self.mistakes))
        self.render()

    def erase(self):
        if self.selected is None or self.solving:
            return
        i = self.selected
        if self.given[i]:
            return
        self.history.append((i, self.puzzle[i], self.cell_state[i]))
        self.puzzle[i] = 0
        self.notes.pop(i, None)
        self.cell_state[i] = None
        self.render()

    def undo(self):
        if self.solving or not self.history:
            return
        i, prev, prev_state = self.history.pop()
        self.puzzle[i], self.cell_state[i] = prev, prev_state
        self.render()

    def hint(self):
        if self.solving:
            return
        empties = [i for i in range(81) if self.puzzle[i] == 0]
        if not empties:
            self.show_msg("The board is already full.", "err")
            return
        pick = random.choice(empties)
        self.history.append((pick, self.puzzle[pick], self.cell_state[pick]))
        self.puzzle[pick] = self.solution[pick]
        self.cell_state[pick] = "hint"
        self.log(f"Hint placed {self.solution[pick]} at {pos(pick)}.", True)
        self.render()

    def check_board(self):
        wrong = sum(1 for i in range(81) if self.puzzle[i] and self.puzzle[i] != self.solution[i])
        if wrong == 0:
            self.show_msg("Everything filled in looks correct so far.", "win")
        else:
            self.show_msg(f"{wrong} cell(s) don't match the solution.", "err")

    # ------------------------------------------------------ AI solve + animation
    def watch_solve(self):
        if self.solving:
            return
        self.clear_log()
        self.log("Starting MRV backtracking search over the remaining empty cells…", True)
        self.log("Techniques: MRV + Degree tie-break + Forward Checking + Backtracking.")

        grid = self.puzzle[:]
        solver = MRVSolver(record=True)
        result = solver.solve(grid)
        if result is None:                       # user's own entries made it unsolvable
            self.log("Current entries conflict with every solution - restarting from the original clues.", True)
            for i in range(81):
                if not self.given[i]:
                    self.puzzle[i], self.cell_state[i] = 0, None
            self.notes = {}
            grid = self.puzzle[:]
            solver = MRVSolver(record=True)
            result = solver.solve(grid)

        self.solving, self.stop_flag, self.trying = True, False, {}
        self.solve_btn.set_enabled(False)
        self.stop_btn.set_enabled(True)
        self.selected = None
        self.show_msg("", "")

        self.events, self.ev_i = solver.events, 0
        self.result, self.stats = result, solver.stats
        self.batch = max(1, len(self.events) // 1200)   # keep long searches watchable
        self._animate()

    def _animate(self):
        if self.stop_flag:
            self._finish(stopped=True)
            return
        n = 0
        while n < self.batch and self.ev_i < len(self.events):
            e = self.events[self.ev_i]
            if e[0] == "log":
                self.log(e[1], e[2])
            elif e[0] == "try":
                self.trying[e[1]] = e[2]
            else:
                self.trying.pop(e[1], None)
            self.ev_i += 1
            n += 1
        self.render()
        if self.ev_i < len(self.events):
            self.anim_id = self.root.after(6, self._animate)
        else:
            self._finish(stopped=False)

    def _finish(self, stopped):
        self.anim_id = None
        self.trying = {}
        if stopped:
            self.log("Search stopped by user.", True)
        elif self.result:
            self.puzzle = self.result[:]
            s = self.stats
            self.log(f"Search complete - {s['tried']} placements tried, {s['backtracks']} backtracks.", True)
            self.log(f"MRV picked {s['mrv']} cells ({s['forced']} were forced, domain size 1); "
                     f"forward checking pruned {s['prunes']} dead-end values.", True)
            self.log("Solution found and applied to the board.", True)
            self.stop_timer()
        self.solving = False
        self.solve_btn.set_enabled(True)
        self.stop_btn.set_enabled(False)
        self.render()

    def stop_solve(self):
        if self.solving:
            self.stop_flag = True

    def halt_animation(self):
        if self.anim_id:
            self.root.after_cancel(self.anim_id)
            self.anim_id = None
        self.solving = False
        self.stop_flag = False
        self.solve_btn.set_enabled(True)
        self.stop_btn.set_enabled(False)

    def on_close(self):
        self.halt_animation()
        self.stop_timer()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    SudokuApp(root)
    root.mainloop()
