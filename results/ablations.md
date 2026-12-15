Tasks solved of 200 fresh ones per benchmark (development seeds). An empty cell: not run there.

|  | L0 | L1 | L2 | L3 | L4 | L5 | L0, far | L1, far | L2, far | L4, far |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The method as it is | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 195 |
| An encoder without keypoints | 200 |  | 39 | (1) |  |  | 200 |  |  |  |
| No rescaling of the latent space | 200 |  |  | (2) |  |  |  |  |  |  |
| SIGReg in place of the inverse model | 200 |  | (3) |  |  |  |  |  |  |  |
| One hypothesis |  |  |  |  | 200 | 200 |  |  |  | 158 |
| Graph without the states of the training data |  |  |  | 200 |  |  | 200 |  |  | 196 |
| Shooting, by the distance at the end | 24 | 23 |  | 88 |  |  | 50 | 8 |  | 17 |
| Shooting, by the distance along the way | 200 | 199 |  | 127 |  |  | 200 | 48 |  | 14 |
| No world model: a table of the training frames | 200 | 200 | 35 | 197 | 200 | 200 | 200 | 195 | 0 | 194 |
| Trained again, from seed 1 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 193 |
| Trained again, from seed 2 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 194 |
| Seed 1, kept though its encoder found nothing |  |  | 45 |  |  |  |  |  | 0 |  |
| Seed 2, kept though its encoder found nothing |  |  | 37 |  |  |  |  |  | 0 |  |
| The best possible policy, which knows the rules | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 194 |

- (1) Not played: 53,515 states in the graph one move from the 4,581 of the training data.
- (2) Not played: 56,789 states in the graph one move from the 4,581 of the training data.
- (3) Not played: 47,001 distinct states among the 60,000 training frames.
