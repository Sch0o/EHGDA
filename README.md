# EHGDA Input Feature Definitions

This repository documents the input feature vectors used by EHGDA for flexible job shop scheduling. The features are listed in their concatenation order.

## Feature dimensions

| Entity | Feature vector | Dimension |
|---|---:|---:|
| Operation node | $x^t_{O_{ij}}$ | $d_O = 9$ |
| Machine node | $x^t_{M_k}$ | $d_M = 6$ |
| Operation-machine compatibility edge | $x^t_{E_{ijk}}$ | $d_E = 4$ |

## Operation-node features

The operation-node feature vector is $x^t_{O_{ij}} \in \mathbb{R}^{9}$.

| Index | Input feature |
|---:|---|
| 1 | Scheduling tag: 0 if $O_{ij}$ is unscheduled and 1 otherwise. |
| 2 | Estimated lower bound of the completion time of $O_{ij}$. |
| 3 | Minimum processing time among compatible machines. Once the operation is scheduled, this component is the assigned processing time. |
| 4 | Initial span of processing time among compatible machines, calculated as the maximum minus the minimum. |
| 5 | Proportion of machines that remain compatible with $O_{ij}$. |
| 6 | Average processing time among compatible machines. Once the operation is scheduled, this component is the assigned processing time. |
| 7 | Job remaining number of operations: number of unscheduled operations in $J_i$. |
| 8 | Job remaining workload: sum of the average processing times of unscheduled operations in $J_i$. |
| 9 | Waiting time: time since the candidate operation became ready, with 0 used for other operations. |

## Machine-node features

The machine-node feature vector is $x^t_{M_k} \in \mathbb{R}^{6}$.

| Index | Input feature |
|---:|---|
| 1 | Working tag: 0 if $M_k$ is free and 1 otherwise. |
| 2 | Number of adjacent uncompleted operations, updated upon assignment. |
| 3 | Number of operations at the current job indices that $M_k$ can process. |
| 4 | Free time: the time when $M_k$ becomes available. |
| 5 | Remaining processing time: time until $M_k$ becomes free, with 0 used for free machines. |
| 6 | Waiting time: time since $M_k$ became free, with 0 used for working machines. |

## Operation-machine compatibility-edge features

The compatibility-edge feature vector is $x^t_{E_{ijk}} \in \mathbb{R}^{4}$.

| Index | Input feature |
|---:|---|
| 1 | Processing time $p_{ij}^{k}$ of $O_{ij}$ on $M_k$. |
| 2 | Ratio of $p_{ij}^{k}$ to the maximum processing time of $O_{ij}$ among machines. |
| 3 | Ratio of $p_{ij}^{k}$ to the maximum processing time on $M_k$ over the current job indices. |
| 4 | Ratio of $p_{ij}^{k}$ to the remaining workload of $J_i$. |
