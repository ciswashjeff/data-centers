import matplotlib.pyplot as plt

def loadInitialState(filename):
    state = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            row = [int(v) for v in line.split(",")]
            state.append(row)
    return state

state = loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/1_mile_B_zero.csv")
rows = len(state)
cols = len(state[0])


# Testing 
print("Grid dimensions:", rows, "x", cols)

for row in state:
    print(row)

# 2D Display
colors = {
    0: (0, 0.6, 0),  # Rural - Green
    1: (1, 1, 0),    # Suburban - Yellow
    2: (1, 0, 0)     # Urban - Red
}

# Convert grid values into colors
color_state = [[colors[v] for v in row] for row in state]

fig, ax = plt.subplots(figsize=(8, 8))

img = ax.imshow(color_state, interpolation='nearest')

ax.set_title("EnviroGrid State")
ax.set_xlabel("Columns")
ax.set_ylabel("Rows")

# Three-color key
ax.scatter([], [], color='green', marker='s', label='Rural')
ax.scatter([], [], color='yellow', marker='s', label='Suburban')
ax.scatter([], [], color='red', marker='s', label='Urban')

ax.legend()

plt.show()