# A model that reads its maze from the frame

Written by `python -m etajepa.maps`. The model without a map is the method trained on 60 mazes, each with the two walls of L1 and its doors in other rows: see [mazes.md](mazes.md). The model with a map has the same encoder and the same latent states. Its predictor was fitted again on the same episodes, and is shown a map of the frame around the keypoints that the latent state moves. Each task plans with the map of its first frame. The table is a table of the same training frames: it learns nothing, and plans in the same way where it knows the frames.

A task is a start and a goal among the free cells of a maze, with a budget of 25 moves. It leads through a door if its start and its goal are in different rooms, or one of them is in a door. Best possible is what the budget allows.

## In the mazes of the training, and in the others

Training seed 0. The model with a map is shown the map around the keypoint that the latent state moves. 60 of the 81 pairs of door rows were shown in training, and the other 21 never. Each door row was shown, with other rows of the other door.

| Tasks in | Played by | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| --- | --- | --- | --- | --- | ---: |
| Mazes that it was shown | The model without a map | 82 of 82 | 8 of 118 | 116 of 118 | 17.5 |
| Mazes that it was shown | The model with a map | 82 of 82 | 116 of 118 | 116 of 118 | 0.1 |
| Mazes that it was shown | The table | 82 of 82 | 57 of 118 | 116 of 118 | 3.1 |
| Mazes that it was not shown | The model without a map | 83 of 83 | 17 of 117 | 117 of 117 | 16.1 |
| Mazes that it was not shown | The model with a map | 83 of 83 | 117 of 117 | 117 of 117 | 0.0 |
| Mazes that it was not shown | The table | 22 of 83 | 3 of 117 | 117 of 117 | 5.2 |

## In three of those mazes

With the tasks that the audited models play in [mazes.md](mazes.md). Among the mazes shown in training: the maze with doors in rows 1 and 7, the maze with doors in rows 7 and 1.

| Tasks in | Played by | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| --- | --- | --- | --- | --- | ---: |
| The maze with doors in rows 1 and 7 | The model without a map | 66 of 66 | 13 of 134 | 134 of 134 | 17.2 |
| The maze with doors in rows 1 and 7 | The model with a map | 66 of 66 | 134 of 134 | 134 of 134 | 0.0 |
| The maze with doors in rows 1 and 7 | The table | 61 of 66 | 38 of 134 | 134 of 134 | 3.6 |
| The maze with doors in rows 3 and 7 | The model without a map | 66 of 66 | 6 of 134 | 134 of 134 | 18.2 |
| The maze with doors in rows 3 and 7 | The model with a map | 66 of 66 | 134 of 134 | 134 of 134 | 0.0 |
| The maze with doors in rows 3 and 7 | The table | 23 of 66 | 2 of 134 | 134 of 134 | 5.3 |
| The maze with doors in rows 7 and 1 | The model without a map | 65 of 65 | 14 of 135 | 135 of 135 | 17.3 |
| The maze with doors in rows 7 and 1 | The model with a map | 65 of 65 | 135 of 135 | 135 of 135 | 0.0 |
| The maze with doors in rows 7 and 1 | The table | 65 of 65 | 135 of 135 | 135 of 135 | 0.0 |

## In mazes of other shapes

The walls are where no model was shown a wall, with doors anywhere in them. No frame of these mazes is in the table. The shapes were chosen before the model with a map had played anywhere but in the mazes of its development, and were played once.

| Tasks in | Played by | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| --- | --- | --- | --- | --- | ---: |
| Walls in columns 2 and 6 | The model without a map | 66 of 71 | 14 of 129 | 128 of 129 | 17.4 |
| Walls in columns 2 and 6 | The model with a map | 62 of 71 | 122 of 129 | 128 of 129 | 0.3 |
| Walls in columns 2 and 6 | The table | 22 of 71 | 3 of 129 | 128 of 129 | 5.7 |
| Walls in rows 3 and 5 | The model without a map | 62 of 65 | 7 of 135 | 135 of 135 | 16.8 |
| Walls in rows 3 and 5 | The model with a map | 63 of 65 | 84 of 135 | 135 of 135 | 4.7 |
| Walls in rows 3 and 5 | The table | 19 of 65 | 0 of 135 | 135 of 135 | 5.7 |
| One wall, in column 4 | The model without a map | 102 of 102 | 8 of 98 | 98 of 98 | 17.1 |
| One wall, in column 4 | The model with a map | 102 of 102 | 98 of 98 | 98 of 98 | 0.0 |
| One wall, in column 4 | The table | 17 of 102 | 1 of 98 | 98 of 98 | 3.6 |

## Other training seeds

Both models trained again from other seeds, on the same episodes, and the same tasks. The model with a map is shown the map around the keypoint (seed 1), the 2 keypoints (seed 2).

| Training seed | Tasks in | Played by | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| ---: | --- | --- | --- | --- | --- | ---: |
| 1 | Mazes that it was shown | The model without a map | 82 of 82 | 9 of 118 | 116 of 118 | 17.2 |
| 1 | Mazes that it was shown | The model with a map | 82 of 82 | 116 of 118 | 116 of 118 | 0.1 |
| 1 | Mazes that it was not shown | The model without a map | 83 of 83 | 13 of 117 | 117 of 117 | 16.7 |
| 1 | Mazes that it was not shown | The model with a map | 83 of 83 | 117 of 117 | 117 of 117 | 0.0 |
| 1 | Walls in columns 2 and 6 | The model without a map | 67 of 71 | 14 of 129 | 128 of 129 | 17.7 |
| 1 | Walls in columns 2 and 6 | The model with a map | 71 of 71 | 127 of 129 | 128 of 129 | 0.4 |
| 1 | Walls in rows 3 and 5 | The model without a map | 60 of 65 | 10 of 135 | 135 of 135 | 17.2 |
| 1 | Walls in rows 3 and 5 | The model with a map | 61 of 65 | 78 of 135 | 135 of 135 | 5.0 |
| 1 | One wall, in column 4 | The model without a map | 102 of 102 | 13 of 98 | 98 of 98 | 16.5 |
| 1 | One wall, in column 4 | The model with a map | 102 of 102 | 98 of 98 | 98 of 98 | 0.0 |
| 2 | Mazes that it was shown | The model without a map | 82 of 82 | 10 of 118 | 116 of 118 | 17.4 |
| 2 | Mazes that it was shown | The model with a map | 82 of 82 | 116 of 118 | 116 of 118 | 0.1 |
| 2 | Mazes that it was not shown | The model without a map | 83 of 83 | 14 of 117 | 117 of 117 | 16.7 |
| 2 | Mazes that it was not shown | The model with a map | 83 of 83 | 117 of 117 | 117 of 117 | 0.0 |
| 2 | Walls in columns 2 and 6 | The model without a map | 68 of 71 | 13 of 129 | 128 of 129 | 17.8 |
| 2 | Walls in columns 2 and 6 | The model with a map | 71 of 71 | 128 of 129 | 128 of 129 | 0.1 |
| 2 | Walls in rows 3 and 5 | The model without a map | 48 of 65 | 7 of 135 | 135 of 135 | 13.7 |
| 2 | Walls in rows 3 and 5 | The model with a map | 34 of 65 | 17 of 135 | 135 of 135 | 11.3 |
| 2 | One wall, in column 4 | The model without a map | 43 of 102 | 3 of 98 | 98 of 98 | 11.8 |
| 2 | One wall, in column 4 | The model with a map | 53 of 102 | 14 of 98 | 98 of 98 | 7.2 |

## What walls in other places do to the latent states

In the mazes that it was shown, a model gives each cell of the agent one latent state, whatever the maze. This is the latent state of the first frame of each task, next to that of its cell: how many are further from it than the threshold beyond which the planner takes two latent states for different ones, and how far the furthest is, in steps of the agent. Both models of a training seed have the same encoder. A diagnostic with the true positions, made after the tasks were played.

| Training seed | Tasks in | First frames | Moved beyond the threshold | Furthest, in steps |
| ---: | --- | ---: | ---: | ---: |
| 0 | Mazes that it was shown | 200 | 0 | 0.00 |
| 0 | Mazes that it was not shown | 200 | 0 | 0.00 |
| 0 | Walls in columns 2 and 6 | 200 | 0 | 0.00 |
| 0 | Walls in rows 3 and 5 | 200 | 9 | 0.59 |
| 0 | One wall, in column 4 | 200 | 0 | 0.10 |
| 1 | Mazes that it was shown | 200 | 0 | 0.00 |
| 1 | Mazes that it was not shown | 200 | 0 | 0.00 |
| 1 | Walls in columns 2 and 6 | 200 | 0 | 0.00 |
| 1 | Walls in rows 3 and 5 | 200 | 27 | 0.73 |
| 1 | One wall, in column 4 | 200 | 0 | 0.43 |
| 2 | Mazes that it was shown | 200 | 0 | 0.00 |
| 2 | Mazes that it was not shown | 200 | 0 | 0.00 |
| 2 | Walls in columns 2 and 6 | 200 | 0 | 0.00 |
| 2 | Walls in rows 3 and 5 | 200 | 179 | 4.83 |
| 2 | One wall, in column 4 | 200 | 169 | 4.57 |

## Development

The model with a map was developed without the 21 mazes that are never shown. Both models were trained on 45 of the other 60 mazes, and played in those and in the 15 set aside. With the whole map, the predictor is shown all of the map from the middle of the frame, not what is around the keypoints.

| Training seed | Tasks in | Played by | Within a room | Through a door | Best possible through a door | Moves into a wall per door task |
| ---: | --- | --- | --- | --- | --- | ---: |
| 0 | The 45 mazes that it was shown | The model without a map | 87 of 87 | 15 of 113 | 112 of 113 | 16.2 |
| 0 | The 45 mazes that it was shown | With the whole map | 87 of 87 | 15 of 113 | 112 of 113 | 15.8 |
| 0 | The 45 mazes that it was shown | The model with a map | 87 of 87 | 112 of 113 | 112 of 113 | 0.0 |
| 0 | The 15 mazes set aside | The model without a map | 84 of 84 | 6 of 116 | 116 of 116 | 17.4 |
| 0 | The 15 mazes set aside | With the whole map | 84 of 84 | 6 of 116 | 116 of 116 | 17.6 |
| 0 | The 15 mazes set aside | The model with a map | 84 of 84 | 116 of 116 | 116 of 116 | 0.0 |
