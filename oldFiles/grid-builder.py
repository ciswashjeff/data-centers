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

state = loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/0.3_mile_A_minus1.csv")
rows = len(state)
cols = len(state[0])

'''
# Testing 

print("Grid dimensions:", rows, "x", cols)
for row in state:
    print(row)
'''

## Makes a 2D display, displayGrid(state) where state should be loadInitialState(filename) from above.
## Debating on whether, imbedding the function so you can only inlcude the file name. 
def displayGrid(state):
    # 2D Display
    colors = {
        -1: (0.5, 0.5, 0.5),  # Gray
        0: (0, 0.6, 0),       # Rural - Green
        1: (1, 1, 0),         # Suburban - Yellow
        2: (1, 0, 0)          # Urban - Red
    }

    # Convert grid values into colors
    color_state = [[colors[v] for v in row] for row in state]

    fig, ax = plt.subplots(figsize=(8, 8))
    # Forgot we were setting our origin to lower, now the county is right side up. when using csvs generated from enviro_Grid_generator...census.py
    img = ax.imshow(color_state, interpolation='nearest', origin='lower')

    ax.set_title("EnviroGrid State")
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")

    # Four-color key
    ax.scatter([], [], color='gray', marker='s', label='Unknown')
    ax.scatter([], [], color='green', marker='s', label='Rural')
    ax.scatter([], [], color='yellow', marker='s', label='Suburban')
    ax.scatter([], [], color='red', marker='s', label='Urban')

    ax.legend()

    return plt.show()

displayGrid(state)
