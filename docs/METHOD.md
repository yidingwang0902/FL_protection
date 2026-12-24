# How a client gets its aggregation weight

The temporal detector uses each client's earlier updates to judge its current one. In these cross-silo simulations the server can inspect each individual update and link it to the same client across rounds. Even a client assigned zero weight still trains and sends its next update.

## Follow one round

The numbers below are the settings of the [protected Fashion-MNIST pilot](../configs/experiments/e3_heterogeneity.yaml), variant 12. The [detector](../src/temporal_fl/detector/temporal_detector.py) also supports other settings and stage ablations.

1. **Remove common motion.** Subtract the coordinate-wise median across submissions from each update. Initialise each client's [reference](../src/temporal_fl/detector/protected_baseline.py) with its own corrected update in round one.
2. **Measure persistent deviation.** Subtract the previous reference from the corrected update. Smooth this residual vector with an [exponential moving average](../src/temporal_fl/detector/persistence.py) using a rate of 0.3. Divide its norm by a common scale fixed in round one.
3. **Compare clients.** The [peer statistic](../src/temporal_fl/detector/peer_calibration.py) centres these measurements on the median and divides by the scaled median absolute deviation. Call the resulting evidence `z`.
4. **Accumulate evidence.** The [suspicion score](../src/temporal_fl/detector/cusum.py) starts at zero. Each round sets `score = max(0, previous_score + z - 3)`.
5. **Update the reference for future rounds.** After initialisation, if the score is at most 2, move the reference 30% towards the corrected update. Otherwise keep the previous reference.
6. **Weight this round's update.** In rounds 1–5 every client gets trust 1 while the detector learns. From round 6, [trust](../src/temporal_fl/detector/response.py) is `max(0, 1 - score / 12)`. The [server](../src/temporal_fl/defences/temporal.py) averages the original submitted updates using trust divided by the sum of all clients' trust. When the sum is zero the model step is zero.

The reference and the aggregation weight respond to different thresholds. For example, a score of 6 pauses reference learning and leaves trust at 0.5. If three clients have trust values of 1, 0.5 and 0, their shares of the aggregate are 2/3, 1/3 and 0. The last client's submission can still affect the peer statistics in steps 1 and 3.

## Read a client history

Run this [hand-written example](../examples/participation.py) after installing the package. It uses the same [history function](../src/temporal_fl/analysis/participation.py) as the study reports. It needs no training, datasets or GPU.

```bash
python examples/participation.py
```

| Client | Trust in rounds 6–10 | First zero | First return | First relapse | Positive rounds at the end |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 0, 0.5, 0, 1, 1 | 6 | 7 | 8 | 2 |
| 1 | 0, 0, 0, 0, 0 | 6 | — | — | 0 |
| 2 | 1, 1, 1, 1, 1 | — | — | — | 5 |
| 3 | 1, 0, 0, 0.5, 1 | 7 | 9 | — | 2 |

Clients 0 and 3 both finish with two positive rounds. Only client 0 lost weight again after returning. Client 1 has no observed return by round 10, so the full wait is unknown. Client 2 never needed to return. A dash in the return column has different meanings for those two clients.

## What the experiments can establish

- The [pause comparisons](REPLICATION.md#reference-pause-comparisons) compare rules in force from the start of training. A change triggered at one selected client's first exclusion would answer a different question.
- Keep the client count, data allocation, seed, local workload and observation window matched. Report outcomes across seeds. Client-rounds from one shared training trajectory are dependent.
- A positive share measures direct participation. Establishing an effect on predictive performance requires a separate evaluation. Likewise, an affected client regaining weight does not on its own establish model damage.
- The server uses individual updates. The implementation provides no formal privacy guarantee or evaluation of an aggregate-only server.

[Report columns and denominators](PAPER_RESULTS.md#read-the-outputs) · [Replication instructions](REPLICATION.md) · [Repository overview](../README.md)
