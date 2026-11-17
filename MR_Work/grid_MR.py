import matplotlib.pyplot as plt
import numpy as np

# Load the initial grid
def loadInitialState(filename):
    state = []

    with open(filename) as f:
        for line in f:
            line = line.strip()

            if line == "":
                continue

            row = [int(v) for v in line.split(",")]
            state.append(row)

    return np.array(state)


# Load Washington County
filename = "../EnviroGrid samples/Washington County 125/suburban&urban/0.3_mile_A_minus1.csv"

state = loadInitialState(filename)

# Grid dimensions
rows, cols = state.shape

# Miles represented by each cell
cell_size = 0.3


# Display the grid
def displayGrid(state):

    colors = {
        -1: (0.5, 0.5, 0.5),
        0: (0, 0.6, 0),
        1: (1, 1, 0),
        2: (1, 0, 0)
    }

    color_state = np.zeros((rows, cols, 3))

    for r in range(rows):
        for c in range(cols):
            color_state[r, c] = colors[state[r, c]]

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(color_state, interpolation="nearest")

    ax.set_title("Washington County Environment Grid")
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")

    # Legend
    for value, color, label in [
        (-1, "gray", "Unknown"),
        (0, "green", "Rural"),
        (1, "yellow", "Suburban"),
        (2, "red", "Urban")
    ]:
        ax.scatter([], [], color=color, marker="s", label=label)

    ax.legend(loc="upper right")

    plt.show()

def analyzeGrid(state):

    rural = np.sum(state == 0)
    suburban = np.sum(state == 1)
    urban = np.sum(state == 2)
    unknown = np.sum(state == -1)

    print("GRID ANALYSIS")
    print("--------------------")

    print("Grid dimensions:", state.shape)
    print("Total cells:", state.size)

    print("Rural cells:", rural)
    print("Suburban cells:", suburban)
    print("Urban cells:", urban)
    print("Unknown cells:", unknown)

    print("Total area:", state.size * (0.3 ** 2), "square miles")


analyzeGrid(state)


displayGrid(state)

analyzeGrid(state)
