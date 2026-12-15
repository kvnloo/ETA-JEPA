# What the models know about walls

Written by `python -m etajepa.mazes`. The maze of L1 and L2 has its doors in rows 1 and 7.

## The audited models with the doors moved

Tasks solved of 200 per maze, within the budget of 25 moves. A task leads through a door if its start and its goal are in different rooms, or one of them is in a door.

| Level | Maze | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| --- | --- | --- | --- | --- | ---: |
| L1 | as trained | 66 of 66 | 134 of 134 | 134 of 134 | 0.0 |
| L1 | one door moved by two cells | 66 of 66 | 24 of 134 | 134 of 134 | 9.5 |
| L1 | both doors moved | 65 of 65 | 1 of 135 | 135 of 135 | 12.8 |
| L2 | as trained | 66 of 66 | 134 of 134 | 134 of 134 | 0.0 |
| L2 | one door moved by two cells | 66 of 66 | 25 of 134 | 134 of 134 | 9.4 |
| L2 | both doors moved | 65 of 65 | 1 of 135 | 135 of 135 | 12.8 |

## What the encoder shows of a maze

The largest distance between the latent states of a maze and of the trained one, with the agent in the same cell. In steps of the agent: the distance between its latent states in two cells, one above the other. In the first two mazes, the rows of the doors have the same sum as in the trained one.

| Encoder | Doors in rows 7 and 1 | Doors in rows 3 and 5 | Doors in rows 1 and 3 | Doors in rows 8 and 8 |
| --- | ---: | ---: | ---: | ---: |
| The audited model of L1 | 0.000000 | 0.000001 | 0.116889 | 0.233778 |
| An encoder with random weights, seed 0 | 0.000000 | 0.000001 | 0.194318 | 0.388636 |
| An encoder with random weights, seed 1 | 0.000001 | 0.000001 | 0.659549 | 1.319097 |
| An encoder with random weights, seed 2 | 0.000001 | 0.000001 | 0.561256 | 1.122511 |

## Trained on 60 mazes

The method with the settings of the audited models, trained from seed 0 on 1,000 episodes that each have one of 60 mazes. It finds 81 states, where the mazes have 3,900.

| Tasks in | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| --- | --- | --- | --- | ---: |
| Mazes that it was shown | 82 of 82 | 8 of 118 | 116 of 118 | 17.5 |
| Mazes that it was not shown | 83 of 83 | 17 of 117 | 117 of 117 | 16.1 |
