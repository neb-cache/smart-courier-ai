import random


def create_grid(size=8):
    return [["." for _ in range(size)] for _ in range(size)]


def generate_obstacles(size, start, goal, obstacle_count=12):
    available_positions = [
        (row, col)
        for row in range(size)
        for col in range(size)
        if (row, col) not in {start, goal}
    ]

    safe_count = min(obstacle_count, len(available_positions))
    return set(random.sample(available_positions, safe_count))


def is_valid_position(pos, size, obstacles):
    row, col = pos
    return 0 <= row < size and 0 <= col < size and pos not in obstacles


def get_neighbors(pos, size, obstacles):
    row, col = pos
    candidates = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
    ]
    return [
        candidate
        for candidate in candidates
        if is_valid_position(candidate, size, obstacles)
    ]


def render_grid_data(size, start, goal, obstacles, path=None):
    grid = create_grid(size)
    path = set(path or [])

    for row, col in obstacles:
        grid[row][col] = "X"

    for row, col in path:
        if (row, col) not in {start, goal} and (row, col) not in obstacles:
            grid[row][col] = "*"

    grid[start[0]][start[1]] = "S"
    grid[goal[0]][goal[1]] = "G"
    return grid


def render_grid_html(size, start, goal, obstacles, path=None, courier_pos=None):
    path = set(path or [])

    cells = []
    for row in range(size):
        for col in range(size):
            pos = (row, col)
            classes = ["courier-cell", "empty-cell"]
            content = ""
            label = f"Empty road at row {row}, column {col}"

            if pos in obstacles:
                classes = ["courier-cell", "obstacle-cell"]
                content = "🚧"
                label = f"Traffic obstacle at row {row}, column {col}"
            elif pos == start:
                classes = ["courier-cell", "start-cell"]
                content = "🏬"
                label = f"Warehouse start at row {row}, column {col}"
            elif pos == goal:
                classes = ["courier-cell", "goal-cell"]
                content = "🏠"
                label = f"Customer goal at row {row}, column {col}"
            elif pos in path:
                classes = ["courier-cell", "path-cell"]
                content = "🟦"
                label = f"Route path at row {row}, column {col}"

            if courier_pos == pos:
                content = f"{content}🚚" if content else "🚚"
                label = f"Courier agent at row {row}, column {col}"

            cells.append(
                f'<div class="{" ".join(classes)}" title="{label}">{content}</div>'
            )

    return f"""
    <style>
        .courier-map-wrapper {{
            width: fit-content;
            max-width: 100%;
            padding: 12px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.18);
            overflow-x: auto;
        }}

        .courier-grid {{
            display: grid;
            grid-template-columns: repeat({size}, 48px);
            gap: 6px;
        }}

        .courier-cell {{
            width: 48px;
            height: 48px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.45);
            font-size: 23px;
            line-height: 1;
            box-sizing: border-box;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }}

        .empty-cell {{
            background: #e5e7eb;
            color: #334155;
        }}

        .start-cell {{
            background: #86efac;
            border-color: #16a34a;
        }}

        .goal-cell {{
            background: #fde68a;
            border-color: #d97706;
        }}

        .obstacle-cell {{
            background: #7f1d1d;
            border-color: #ef4444;
        }}

        .path-cell {{
            background: #1d4ed8;
            border-color: #60a5fa;
        }}

        .courier-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px 14px;
            margin-top: 12px;
            font-size: 0.92rem;
            color: inherit;
        }}

        .courier-legend span {{
            white-space: nowrap;
        }}

        @media (max-width: 640px) {{
            .courier-grid {{
                grid-template-columns: repeat({size}, 38px);
                gap: 5px;
            }}

            .courier-cell {{
                width: 38px;
                height: 38px;
                font-size: 19px;
                border-radius: 7px;
            }}
        }}
    </style>
    <div class="courier-map-wrapper">
        <div class="courier-grid">
            {''.join(cells)}
        </div>
        <div class="courier-legend">
            <span>🏬 Warehouse / Start</span>
            <span>🏠 Customer / Goal</span>
            <span>🚧 Traffic obstacle</span>
            <span>🟦 Route path</span>
            <span>🚚 Courier agent</span>
            <span>⬜ Empty road</span>
        </div>
    </div>
    """
