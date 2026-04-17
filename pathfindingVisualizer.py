import pygame
import math
import random
from queue import PriorityQueue
from collections import deque

GRID_WIDTH = 700
SIDEBAR_WIDTH = 220
WIDTH = GRID_WIDTH + SIDEBAR_WIDTH
HEIGHT = 700

WIN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("A* Pathfinding")

# ── Colour palette ──────────────────────────────────────────────────────────
BG          = (15,  17,  23)   # deep navy – window bg
PANEL_BG    = (22,  26,  35)   # sidebar bg
PANEL_LINE  = (38,  44,  58)   # divider
CELL_EMPTY  = (28,  33,  45)   # unvisited cell
CELL_GRID   = (35,  41,  55)   # grid lines
BARRIER     = (12,  14,  20)   # wall
START_COL   = (255, 183,  77)  # amber
END_COL     = (64,  196, 180)  # teal
OPEN_COL    = (72,  199, 116)  # green – frontier
CLOSED_COL  = (61,   90, 254)  # blue – visited
PATH_COL    = (255, 100, 130)  # pink – final path
OPEN2_COL   = (180,  80, 255)  # purple – bidirectional second frontier
TEXT_PRI    = (230, 232, 240)
TEXT_SEC    = (110, 118, 145)
ACCENT      = (255, 183,  77)
BTN_BG      = (38,  44,  58)
BTN_HOVER   = (52,  60,  80)
BTN_ACTIVE  = (255, 183,  77)
BTN_TXT_ACT = (15,  17,  23)

pygame.init()
pygame.font.init()

FONT_LG  = pygame.font.SysFont("Segoe UI", 15, bold=True)
FONT_MD  = pygame.font.SysFont("Segoe UI", 13)
FONT_SM  = pygame.font.SysFont("Segoe UI", 11)
FONT_TTL = pygame.font.SysFont("Segoe UI", 18, bold=True)

# ── State ────────────────────────────────────────────────────────────────────
state = {
    "allow_diagonal": False,
    "speed": 3,
    "nodes_visited": 0,
    "path_length": 0,
    "status": "idle",
    "selected_algo": "A*",
}

SPEED_DELAYS = {1: 60, 2: 20, 3: 5, 4: 1, 5: 0}  # ms delay per step

# ── Node ─────────────────────────────────────────────────────────────────────
class Node:
    def __init__(self, row, col, width, total_rows):
        self.row = row
        self.col = col
        self.x = col * width          # pixel x (col → horizontal)
        self.y = row * width          # pixel y (row → vertical)
        self.colour = CELL_EMPTY
        self.neighbours = []
        self.width = width
        self.total_rows = total_rows

    def get_pos(self): return self.row, self.col
    def is_closed(self):  return self.colour == CLOSED_COL
    def is_open(self):    return self.colour == OPEN_COL
    def is_open2(self):   return self.colour == OPEN2_COL
    def is_barrier(self): return self.colour == BARRIER
    def is_start(self):   return self.colour == START_COL
    def is_end(self):     return self.colour == END_COL

    def reset(self):        self.colour = CELL_EMPTY
    def make_start(self):   self.colour = START_COL
    def make_closed(self):  self.colour = CLOSED_COL
    def make_open(self):    self.colour = OPEN_COL
    def make_open2(self):   self.colour = OPEN2_COL
    def make_barrier(self): self.colour = BARRIER
    def make_end(self):     self.colour = END_COL
    def make_path(self):    self.colour = PATH_COL

    def draw(self, win):
        r = max(2, self.width // 5)
        pygame.draw.rect(win, self.colour,
                         (self.x + 1, self.y + 1, self.width - 2, self.width - 2),
                         border_radius=r)

    def update_neighbours(self, grid):
        self.neighbours = []
        R, C = self.total_rows, self.total_rows
        dirs = [(1,0),(-1,0),(0,1),(0,-1)]
        if state["allow_diagonal"]:
            dirs += [(1,1),(1,-1),(-1,1),(-1,-1)]
        for dr, dc in dirs:
            nr, nc = self.row + dr, self.col + dc
            if 0 <= nr < R and 0 <= nc < C:
                nb = grid[nr][nc]
                if not nb.is_barrier():
                    # prevent diagonal cutting through walls
                    if abs(dr) == 1 and abs(dc) == 1:
                        if grid[self.row][nc].is_barrier() or grid[nr][self.col].is_barrier():
                            continue
                    self.neighbours.append(nb)

    def __lt__(self, other): return False


# ── Heuristic ────────────────────────────────────────────────────────────────
def h(p1, p2):
    r1,c1 = p1; r2,c2 = p2
    if state["allow_diagonal"]:
        return math.sqrt((r1-r2)**2 + (c1-c2)**2)
    return abs(r1-r2) + abs(c1-c2)


# ── Path reconstruction ───────────────────────────────────────────────────────
def reconstruct_path(came_from, current, draw_fn):
    length = 0
    while current in came_from:
        current = came_from[current]
        current.make_path()
        length += 1
        draw_fn()
    state["path_length"] = length
    state["status"] = "found"


# ── A* algorithm ─────────────────────────────────────────────────────────────
def algorithm(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    count = 0
    open_set = PriorityQueue()
    open_set.put((0, count, start))
    came_from = {}
    g_score = {spot: float("inf") for row in grid for spot in row}
    g_score[start] = 0
    f_score = {spot: float("inf") for row in grid for spot in row}
    f_score[start] = h(start.get_pos(), end.get_pos())
    open_set_hash = {start}
    delay = SPEED_DELAYS[state["speed"]]

    while not open_set.empty():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        current = open_set.get()[2]
        open_set_hash.remove(current)

        if current == end:
            reconstruct_path(came_from, end, draw_fn)
            end.make_end()
            return True

        for nb in current.neighbours:
            w = math.dist(current.get_pos(), nb.get_pos())
            temp_g = g_score[current] + w
            if temp_g < g_score[nb]:
                came_from[nb] = current
                g_score[nb] = temp_g
                f_score[nb] = temp_g + h(nb.get_pos(), end.get_pos())
                if nb not in open_set_hash:
                    count += 1
                    open_set.put((f_score[nb], count, nb))
                    open_set_hash.add(nb)
                    nb.make_open()

        if delay:
            pygame.time.delay(delay)
        draw_fn()
        if current != start:
            current.make_closed()
            state["nodes_visited"] += 1

    state["status"] = "no_path"
    return False


# ── BFS ───────────────────────────────────────────────────────────────────────
def bfs(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    queue = deque([start])
    came_from = {start: None}
    delay = SPEED_DELAYS[state["speed"]]

    while queue:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        current = queue.popleft()

        if current == end:
            # reconstruct
            length = 0
            node = end
            while came_from[node] is not None:
                node = came_from[node]
                node.make_path()
                length += 1
                draw_fn()
            end.make_end(); start.make_start()
            state["path_length"] = length
            state["status"] = "found"
            return True

        for nb in current.neighbours:
            if nb not in came_from:
                came_from[nb] = current
                queue.append(nb)
                if nb != end:
                    nb.make_open()

        if delay: pygame.time.delay(delay)
        draw_fn()
        if current != start:
            current.make_closed()
            state["nodes_visited"] += 1

    state["status"] = "no_path"
    return False


# ── DFS ───────────────────────────────────────────────────────────────────────
def dfs(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    stack = [start]
    came_from = {start: None}
    delay = SPEED_DELAYS[state["speed"]]

    while stack:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        current = stack.pop()

        if current == end:
            length = 0
            node = end
            while came_from[node] is not None:
                node = came_from[node]
                node.make_path()
                length += 1
                draw_fn()
            end.make_end(); start.make_start()
            state["path_length"] = length
            state["status"] = "found"
            return True

        if current.is_closed():
            continue

        for nb in current.neighbours:
            if nb not in came_from:
                came_from[nb] = current
                stack.append(nb)
                if nb != end:
                    nb.make_open()

        if delay: pygame.time.delay(delay)
        draw_fn()
        if current != start:
            current.make_closed()
            state["nodes_visited"] += 1

    state["status"] = "no_path"
    return False


# ── Dijkstra ──────────────────────────────────────────────────────────────────
def dijkstra(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    count = 0
    pq = PriorityQueue()
    pq.put((0, count, start))
    came_from = {}
    dist = {spot: float("inf") for row in grid for spot in row}
    dist[start] = 0
    in_queue = {start}
    delay = SPEED_DELAYS[state["speed"]]

    while not pq.empty():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        current = pq.get()[2]
        in_queue.discard(current)

        if current == end:
            reconstruct_path(came_from, end, draw_fn)
            end.make_end()
            return True

        for nb in current.neighbours:
            w = math.dist(current.get_pos(), nb.get_pos())
            new_dist = dist[current] + w
            if new_dist < dist[nb]:
                came_from[nb] = current
                dist[nb] = new_dist
                if nb not in in_queue:
                    count += 1
                    pq.put((new_dist, count, nb))
                    in_queue.add(nb)
                    if nb != end:
                        nb.make_open()

        if delay: pygame.time.delay(delay)
        draw_fn()
        if current != start:
            current.make_closed()
            state["nodes_visited"] += 1

    state["status"] = "no_path"
    return False


# ── Greedy Best-First ─────────────────────────────────────────────────────────
def greedy(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    count = 0
    pq = PriorityQueue()
    pq.put((h(start.get_pos(), end.get_pos()), count, start))
    came_from = {}
    visited = {start}
    delay = SPEED_DELAYS[state["speed"]]

    while not pq.empty():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        current = pq.get()[2]

        if current == end:
            reconstruct_path(came_from, end, draw_fn)
            end.make_end()
            return True

        for nb in current.neighbours:
            if nb not in visited:
                visited.add(nb)
                came_from[nb] = current
                count += 1
                pq.put((h(nb.get_pos(), end.get_pos()), count, nb))
                if nb != end:
                    nb.make_open()

        if delay: pygame.time.delay(delay)
        draw_fn()
        if current != start:
            current.make_closed()
            state["nodes_visited"] += 1

    state["status"] = "no_path"
    return False


# ── Bidirectional BFS ─────────────────────────────────────────────────────────
def bidirectional_bfs(draw_fn, grid, start, end):
    state["nodes_visited"] = 0
    state["status"] = "running"
    delay = SPEED_DELAYS[state["speed"]]

    fwd_queue  = deque([start])
    bwd_queue  = deque([end])
    fwd_parent = {start: None}
    bwd_parent = {end: None}

    def build_path(meet):
        # forward half
        node = meet
        fwd_nodes = []
        while fwd_parent.get(node) is not None:
            node = fwd_parent[node]
            fwd_nodes.append(node)
        for n in fwd_nodes:
            if not n.is_start():
                n.make_path()
            draw_fn()
        # backward half
        node = meet
        bwd_nodes = []
        while bwd_parent.get(node) is not None:
            node = bwd_parent[node]
            bwd_nodes.append(node)
        for n in bwd_nodes:
            if not n.is_end():
                n.make_path()
            draw_fn()
        state["path_length"] = len(fwd_nodes) + len(bwd_nodes)
        state["status"] = "found"
        end.make_end(); start.make_start()

    while fwd_queue and bwd_queue:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return

        # expand forward
        if fwd_queue:
            current = fwd_queue.popleft()
            if current in bwd_parent:
                build_path(current); return True
            for nb in current.neighbours:
                if nb not in fwd_parent:
                    fwd_parent[nb] = current
                    fwd_queue.append(nb)
                    if nb != end and nb != start:
                        nb.make_open()
            if current != start:
                current.make_closed()
                state["nodes_visited"] += 1

        # expand backward
        if bwd_queue:
            current = bwd_queue.popleft()
            if current in fwd_parent:
                build_path(current); return True
            for nb in current.neighbours:
                if nb not in bwd_parent:
                    bwd_parent[nb] = current
                    bwd_queue.append(nb)
                    if nb != start and nb != end:
                        nb.make_open2()
            if current != end:
                current.make_closed()
                state["nodes_visited"] += 1

        if delay: pygame.time.delay(delay)
        draw_fn()

    state["status"] = "no_path"
    return False


# ── Dispatcher ────────────────────────────────────────────────────────────────
ALGO_MAP = {
    "A*":         algorithm,
    "Dijkstra":   dijkstra,
    "BFS":        bfs,
    "DFS":        dfs,
    "Greedy":     greedy,
    "Bi-BFS":     bidirectional_bfs,
}
ALGO_KEYS = list(ALGO_MAP.keys())

def run_selected(draw_fn, grid, start, end):
    return ALGO_MAP[state["selected_algo"]](draw_fn, grid, start, end)


# ── Grid helpers ──────────────────────────────────────────────────────────────
def make_grid(rows, width):
    grid = []
    gap = width // rows
    for i in range(rows):
        grid.append([Node(i, j, gap, rows) for j in range(rows)])
    return grid


def draw_grid_lines(win, rows, width):
    gap = width // rows
    for i in range(rows + 1):
        pygame.draw.line(win, CELL_GRID, (0, i * gap), (width, i * gap))
        pygame.draw.line(win, CELL_GRID, (i * gap, 0), (i * gap, width))


# ── Templates ─────────────────────────────────────────────────────────────────
def create_neighbourhood_template(grid):
    rows = len(grid)  # 45

    def fill(r, c, h, w):
        for dr in range(h):
            for dc in range(w):
                if 0 <= r+dr < rows and 0 <= c+dc < rows:
                    grid[r+dr][c+dc].make_barrier()

    def clear(r, c, h, w):
        for dr in range(h):
            for dc in range(w):
                if 0 <= r+dr < rows and 0 <= c+dc < rows:
                    grid[r+dr][c+dc].reset()

    # Start everything as barrier (solid land), then carve roads and yards
    for r in range(rows):
        for c in range(rows):
            grid[r][c].make_barrier()

    # ── Main road: horizontal, 3 cells wide, runs full width at row 21-23 ───
    clear(21, 0, 3, rows)

    # ── Side streets: 2 cells wide, branch north & south from main road ─────
    # Street A at col 5-6
    clear(0,  5, 21, 2)   # north arm
    clear(24, 5, 21, 2)   # south arm
    # Street B at col 18-19
    clear(0,  18, 21, 2)
    clear(24, 18, 21, 2)
    # Street C at col 31-32
    clear(0,  31, 21, 2)
    clear(24, 31, 5,  2)   # south arm shorter — dead end / cul-de-sac
    # Street D at col 40-41 (north only — leads to cul-de-sac)
    clear(0,  40, 18, 2)

    # ── Cul-de-sac bulb at top of street D (rows 0-5, cols 37-44) ───────────
    clear(0, 37, 5, 8)   # open the bulb area
    # Re-block the centre island of the cul-de-sac roundabout
    fill(1, 39, 3, 4)

    # ── North side houses (above main road, between side streets) ────────────
    # Each house: 4 wide × 3 tall, set back 2 cells from the side street,
    # with a 1-cell gap (driveway) between house and street edge

    # Between street A (col 7) and street B (col 17) — 3 houses per side
    #   house plots at cols: 8-11, 12-15  (2 houses, 1-cell gap between)
    fill(2,  8,  3, 4)   # house A1
    fill(7,  8,  3, 4)   # house A2
    fill(12, 8,  3, 4)   # house A3
    fill(2,  13, 3, 4)   # house B1
    fill(7,  13, 3, 4)   # house B2
    fill(12, 13, 3, 4)   # house B3
    fill(17, 8,  3, 4)   # house A4 (close to main road)
    fill(17, 13, 3, 4)   # house B4

    # Between street B (col 20) and street C (col 30)
    fill(2,  21, 3, 4)
    fill(7,  21, 3, 4)
    fill(12, 21, 3, 4)
    fill(17, 21, 3, 4)
    fill(2,  26, 3, 4)
    fill(7,  26, 3, 4)
    fill(12, 26, 3, 4)
    fill(17, 26, 3, 4)

    # Between street C (col 33) and street D (col 39) — narrower plots
    fill(2,  34, 3, 4)
    fill(8,  34, 3, 4)
    fill(14, 34, 3, 4)
    fill(18, 34, 3, 4)

    # Left of street A (col 0-4) — a couple of houses on left edge
    fill(3,  0,  3, 4)
    fill(10, 0,  3, 4)
    fill(17, 0,  3, 4)

    # ── South side houses (below main road, rows 24-44) ───────────────────────
    # Mirror layout south of main road

    # Left edge
    fill(25, 0,  3, 4)
    fill(31, 0,  3, 4)
    fill(38, 0,  3, 4)

    # Between street A and B south
    fill(25, 8,  3, 4)
    fill(31, 8,  3, 4)
    fill(37, 8,  3, 4)
    fill(25, 13, 3, 4)
    fill(31, 13, 3, 4)
    fill(37, 13, 3, 4)

    # Between street B and C south
    fill(25, 21, 3, 4)
    fill(31, 21, 3, 4)
    fill(37, 21, 3, 4)
    fill(25, 26, 3, 4)
    fill(31, 26, 3, 4)
    fill(37, 26, 3, 4)

    # Between street C and right edge south — park instead of houses
    # Small park: open rectangle with a fence perimeter
    clear(26, 33, 16, 11)   # park interior open
    fill(26, 33, 16, 1)     # left fence
    fill(26, 43, 16, 1)     # right fence
    fill(26, 33, 1,  11)    # top fence
    fill(41, 33, 1,  11)    # bottom fence
    # Gate openings in fence
    clear(33, 33, 2, 1)     # left gate
    clear(33, 43, 2, 1)     # right gate
    clear(26, 38, 1, 2)     # top gate

    # ── Start on main road left edge, End on main road right edge ────────────
    grid[22][0].make_start()
    grid[22][44].make_end()
    return grid[22][0], grid[22][44]


def create_maze_template(grid):
    rows = len(grid); cols = len(grid[0])
    for i in range(rows):
        for j in range(cols):
            if random.random() < 0.3:
                grid[i][j].make_barrier()
    return None, None


# ── Sidebar UI ────────────────────────────────────────────────────────────────
def draw_sidebar(win, buttons_out):
    sx = GRID_WIDTH
    pygame.draw.rect(win, PANEL_BG, (sx, 0, SIDEBAR_WIDTH, HEIGHT))
    pygame.draw.line(win, PANEL_LINE, (sx, 0), (sx, HEIGHT))

    y = 14
    title = FONT_TTL.render("Pathfinding", True, TEXT_PRI)
    win.blit(title, (sx + 16, y))
    y += 24
    sub = FONT_SM.render("Algorithm Visualiser", True, TEXT_SEC)
    win.blit(sub, (sx + 18, y))
    y += 18

    pygame.draw.line(win, PANEL_LINE, (sx + 12, y), (sx + SIDEBAR_WIDTH - 12, y))
    y += 10

    # ── Algorithm selector ───────────────────────────────────────────────────
    algo_lbl = FONT_SM.render("Algorithm", True, TEXT_SEC)
    win.blit(algo_lbl, (sx+16, y)); y += 15

    algo_rects = []
    bw = (SIDEBAR_WIDTH - 28 - 4) // 3
    for i, name in enumerate(ALGO_KEYS):
        col_i = i % 3
        row_i = i // 3
        ax = sx + 14 + col_i * (bw + 2)
        ay = y + row_i * 27
        active = (state["selected_algo"] == name)
        bg = BTN_ACTIVE if active else BTN_BG
        tc = BTN_TXT_ACT if active else TEXT_PRI
        r = pygame.Rect(ax, ay, bw, 22)
        pygame.draw.rect(win, bg, r, border_radius=5)
        t = FONT_SM.render(name, True, tc)
        win.blit(t, (r.x + (bw - t.get_width())//2, r.y + 5))
        algo_rects.append((r, ("algo", name)))
    y += (len(ALGO_KEYS) // 3) * 27 + 8

    pygame.draw.line(win, PANEL_LINE, (sx+12, y), (sx+SIDEBAR_WIDTH-12, y)); y += 8

    # ── Stats ────────────────────────────────────────────────────────────────
    def stat(label, val, yy):
        lbl = FONT_SM.render(label, True, TEXT_SEC)
        win.blit(lbl, (sx + 16, yy))
        v = FONT_LG.render(str(val), True, ACCENT)
        win.blit(v, (sx + SIDEBAR_WIDTH - v.get_width() - 16, yy))

    stat("Nodes visited", state["nodes_visited"], y);  y += 18
    stat("Path length",   state["path_length"],   y);  y += 18

    status_map = {
        "idle":     ("Waiting…",   TEXT_SEC),
        "running":  ("Running…",   (100,200,255)),
        "found":    ("Path found", (72,196,116)),
        "no_path":  ("No path!",   (255,100,100)),
    }
    stxt, scol = status_map[state["status"]]
    sl = FONT_MD.render(stxt, True, scol)
    win.blit(sl, (sx + 16, y)); y += 20

    pygame.draw.line(win, PANEL_LINE, (sx+12, y), (sx+SIDEBAR_WIDTH-12, y)); y += 8

    # ── Speed buttons ────────────────────────────────────────────────────────
    speed_lbl = FONT_SM.render("Speed", True, TEXT_SEC)
    win.blit(speed_lbl, (sx+16, y)); y += 15

    speed_rects = []
    sbw = 28; gap2 = 5; total = len(["1","2","3","4","∞"])*(sbw+gap2)-gap2
    bx = sx + (SIDEBAR_WIDTH - total)//2
    for i, lbl in enumerate(["1","2","3","4","∞"]):
        spd = i+1
        active = (state["speed"] == spd)
        col  = BTN_ACTIVE if active else BTN_BG
        tcol = BTN_TXT_ACT if active else TEXT_PRI
        r = pygame.Rect(bx + i*(sbw+gap2), y, sbw, 22)
        pygame.draw.rect(win, col, r, border_radius=5)
        t = FONT_MD.render(lbl, True, tcol)
        win.blit(t, (r.x + (sbw - t.get_width())//2, r.y + 4))
        speed_rects.append((r, spd))
    y += 30

    pygame.draw.line(win, PANEL_LINE, (sx+12, y), (sx+SIDEBAR_WIDTH-12, y)); y += 8

    # ── Diagonal toggle ──────────────────────────────────────────────────────
    diag_lbl = FONT_SM.render("Diagonal movement", True, TEXT_SEC)
    win.blit(diag_lbl, (sx+16, y))
    tog_w, tog_h = 38, 20
    tog_x = sx + SIDEBAR_WIDTH - tog_w - 16
    tog_col = (72,196,116) if state["allow_diagonal"] else BTN_BG
    tog_rect = pygame.Rect(tog_x, y, tog_w, tog_h)
    pygame.draw.rect(win, tog_col, tog_rect, border_radius=10)
    knob_x = tog_x + tog_w - tog_h + 2 if state["allow_diagonal"] else tog_x + 2
    pygame.draw.circle(win, TEXT_PRI, (knob_x + (tog_h-4)//2, y + tog_h//2), (tog_h-4)//2)
    y += tog_h + 10

    pygame.draw.line(win, PANEL_LINE, (sx+12, y), (sx+SIDEBAR_WIDTH-12, y)); y += 8

    # ── Action buttons ───────────────────────────────────────────────────────
    named_buttons = []
    def action_btn(label, yy, accent=False):
        r = pygame.Rect(sx+14, yy, SIDEBAR_WIDTH-28, 28)
        col = (255,183,77) if accent else BTN_BG
        tc  = BTN_TXT_ACT if accent else TEXT_PRI
        pygame.draw.rect(win, col, r, border_radius=6)
        t = FONT_MD.render(label, True, tc)
        win.blit(t, (r.x + (r.width-t.get_width())//2, r.y + 7))
        named_buttons.append((r, label))
        return yy + 32

    y = action_btn("▶  Run  (Space)", y, accent=True)
    y = action_btn("Neighbourhood",  y)
    y = action_btn("Random Maze",    y)
    y = action_btn("Clear Path",     y)
    y = action_btn("Reset All",      y)

    pygame.draw.line(win, PANEL_LINE, (sx+12, y), (sx+SIDEBAR_WIDTH-12, y)); y += 8

    # ── Legend ───────────────────────────────────────────────────────────────
    legend = [
        (START_COL,   "Start"),
        (END_COL,     "End"),
        (BARRIER,     "Wall"),
        (OPEN_COL,    "Frontier"),
        (OPEN2_COL,   "Frontier (back)"),
        (CLOSED_COL,  "Visited"),
        (PATH_COL,    "Path"),
    ]
    for col, lbl in legend:
        pygame.draw.rect(win, col, (sx+16, y+3, 10, 10), border_radius=2)
        t = FONT_SM.render(lbl, True, TEXT_SEC)
        win.blit(t, (sx+32, y))
        y += 17

    # ── Keys hint ───────────────────────────────────────────────────────────
    y += 4
    for hint in ["LClick: place  RClick: erase", "Space: run  C: reset"]:
        t = FONT_SM.render(hint, True, TEXT_SEC)
        win.blit(t, (sx+16, y)); y += 14

    buttons_out.clear()
    buttons_out.extend(named_buttons)
    buttons_out.extend(speed_rects)
    buttons_out.extend(algo_rects)
    buttons_out.append((tog_rect, "toggle_diagonal"))


def draw(win, grid, rows, buttons_out):
    win.fill(BG)
    pygame.draw.rect(win, CELL_EMPTY, (0, 0, GRID_WIDTH, HEIGHT))
    for row in grid:
        for node in row:
            node.draw(win)
    draw_grid_lines(win, rows, GRID_WIDTH)
    draw_sidebar(win, buttons_out)
    pygame.display.update()


def get_clicked_pos(pos, rows):
    gap = GRID_WIDTH // rows
    x, y = pos
    row = y // gap
    col = x // gap
    return min(row, rows-1), min(col, rows-1)


# ── Clear only algorithm colours (keep barriers/start/end) ───────────────────
def clear_path(grid):
    for row in grid:
        for node in row:
            if node.colour in (OPEN_COL, CLOSED_COL, PATH_COL):
                node.reset()
    state["nodes_visited"] = 0
    state["path_length"] = 0
    state["status"] = "idle"


# ── Main ─────────────────────────────────────────────────────────────────────
def main(win):
    ROWS = 45
    grid = make_grid(ROWS, GRID_WIDTH)
    start = None
    end   = None
    run   = True
    started = False
    is_drawing = False
    buttons: list = []

    clock = pygame.time.Clock()

    while run:
        draw(win, grid, ROWS, buttons)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False

            # ── keyboard ────────────────────────────────────────────────────
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE and start and end and not started:
                    for row in grid:
                        for spot in row:
                            spot.update_neighbours(grid)
                    started = True
                    run_selected(lambda: draw(win, grid, ROWS, buttons), grid, start, end)
                    started = False

                if event.key == pygame.K_c:
                    start = end = None
                    grid = make_grid(ROWS, GRID_WIDTH)
                    state.update(nodes_visited=0, path_length=0, status="idle")

                if event.key == pygame.K_r:
                    clear_path(grid)

            # ── mouse down ──────────────────────────────────────────────────
            if event.type == pygame.MOUSEBUTTONDOWN:
                is_drawing = True
                pos = pygame.mouse.get_pos()

                # sidebar click?
                if pos[0] >= GRID_WIDTH:
                    for rect, tag in buttons:
                        if rect.collidepoint(pos):
                            if tag == "▶  Run  (Space)":
                                if start and end and not started:
                                    for row in grid:
                                        for spot in row:
                                            spot.update_neighbours(grid)
                                    started = True
                                    run_selected(lambda: draw(win, grid, ROWS, buttons), grid, start, end)
                                    started = False
                            elif tag == "Neighbourhood":
                                grid = make_grid(ROWS, GRID_WIDTH)
                                state.update(nodes_visited=0, path_length=0, status="idle")
                                start, end = create_neighbourhood_template(grid)
                            elif tag == "Random Maze":
                                grid = make_grid(ROWS, GRID_WIDTH)
                                state.update(nodes_visited=0, path_length=0, status="idle")
                                start = end = None
                                create_maze_template(grid)
                            elif tag == "Clear Path":
                                clear_path(grid)
                            elif tag == "Reset All":
                                start = end = None
                                grid = make_grid(ROWS, GRID_WIDTH)
                                state.update(nodes_visited=0, path_length=0, status="idle")
                            elif tag == "toggle_diagonal":
                                state["allow_diagonal"] = not state["allow_diagonal"]
                            elif isinstance(tag, int):   # speed button
                                state["speed"] = tag
                            elif isinstance(tag, tuple) and tag[0] == "algo":
                                state["selected_algo"] = tag[1]
                    continue   # don't fall through to grid

                # grid click
                if started: continue
                row, col = get_clicked_pos(pos, ROWS)
                spot = grid[row][col]
                if event.button == 1:  # left
                    if not start and spot != end:
                        start = spot; start.make_start()
                    elif not end and spot != start:
                        end = spot; end.make_end()
                    elif spot != end and spot != start:
                        spot.make_barrier()
                elif event.button == 3:  # right
                    spot.reset()
                    if spot == start: start = None
                    if spot == end:   end   = None

            if event.type == pygame.MOUSEBUTTONUP:
                is_drawing = False

            if event.type == pygame.MOUSEMOTION and is_drawing:
                pos = pygame.mouse.get_pos()
                if pos[0] < GRID_WIDTH and not started:
                    if pygame.mouse.get_pressed()[0]:
                        row, col = get_clicked_pos(pos, ROWS)
                        spot = grid[row][col]
                        if spot != end and spot != start:
                            spot.make_barrier()
                    elif pygame.mouse.get_pressed()[2]:
                        row, col = get_clicked_pos(pos, ROWS)
                        spot = grid[row][col]
                        spot.reset()
                        if spot == start: start = None
                        if spot == end:   end   = None

        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main(WIN)