import heapq
import sys
from itertools import count


N = 4
GOAL = tuple(range(1, 16)) + (0,)
GOAL_POS = {tile: divmod(tile - 1, N) for tile in range(1, 16)}
MANHATTAN = [[0] * 16 for _ in range(16)]
for tile in range(1, 16):
    goal_r, goal_c = GOAL_POS[tile]
    for pos in range(16):
        r, c = divmod(pos, N)
        MANHATTAN[tile][pos] = abs(r - goal_r) + abs(c - goal_c)


def matching_size(mask, edges):
    """Maximum number of vertex-disjoint conflict pairs in a line."""
    best = [0] * (1 << N)
    for used in range(1 << N):
        if best[used] < 0:
            continue
        for a, b in edges:
            pair = (1 << a) | (1 << b)
            if mask & pair == pair and used & pair == 0:
                nxt = used | pair
                best[nxt] = max(best[nxt], best[used] + 1)
    return max(best)


def heuristic(state):
    distance = 0
    for pos, tile in enumerate(state):
        if tile:
            distance += MANHATTAN[tile][pos]

    conflicts = 0
    for row in range(N):
        tiles = [state[row * N + col] for col in range(N)]
        edges = []
        for a in range(N):
            ta = tiles[a]
            if ta and GOAL_POS[ta][0] == row:
                for b in range(a + 1, N):
                    tb = tiles[b]
                    if tb and GOAL_POS[tb][0] == row and GOAL_POS[ta][1] > GOAL_POS[tb][1]:
                        edges.append((a, b))
        conflicts += matching_size((1 << N) - 1, edges)

    for col in range(N):
        tiles = [state[row * N + col] for row in range(N)]
        edges = []
        for a in range(N):
            ta = tiles[a]
            if ta and GOAL_POS[ta][1] == col:
                for b in range(a + 1, N):
                    tb = tiles[b]
                    if tb and GOAL_POS[tb][1] == col and GOAL_POS[ta][0] > GOAL_POS[tb][0]:
                        edges.append((a, b))
        conflicts += matching_size((1 << N) - 1, edges)
    return distance + 2 * conflicts


def solve(start):
    if start == GOAL:
        return 0

    serial = count()
    start_blank = start.index(0)
    frontier = [(heuristic(start), 0, next(serial), start, start_blank)]
    best_g = {start: 0}

    while frontier:
        _, g, _, state, blank = heapq.heappop(frontier)
        if g != best_g.get(state):
            continue
        if state == GOAL:
            return g

        row, col = divmod(blank, N)
        neighbors = []
        if row > 0:
            neighbors.append(blank - N)
        if row + 1 < N:
            neighbors.append(blank + N)
        if col > 0:
            neighbors.append(blank - 1)
        if col + 1 < N:
            neighbors.append(blank + 1)

        for pos in neighbors:
            board = list(state)
            board[blank], board[pos] = board[pos], board[blank]
            nxt = tuple(board)
            new_g = g + 1
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                heapq.heappush(frontier, (new_g + heuristic(nxt), new_g, next(serial), nxt, pos))


def main():
    values = list(map(int, sys.stdin.buffer.read().split()))
    if len(values) != 16:
        raise ValueError("expected 16 integers")
    print(solve(tuple(values)))


if __name__ == "__main__":
    main()
