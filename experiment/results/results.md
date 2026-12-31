# Experiment: sac_validation

**Game:** CarRacing-v3

## Timings

- **Start:** 2026-12-31 12:06:28
- **End:** 2026-12-31 13:56:28
- **Total runtime:** 1h 49m 59.8s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 49m 58.7s |

## Run Parameters

### Code Version

`0.10.12+g5e8d9cd`

### Training

| Parameter | Value |
|-----------|-------|
| track | car_racing |
| n_sims | 5000 |
| in_game_episode_s | 20.0 |
| policy_type | sac |
| policy_params | {'total_timesteps': 5000000, 'buffer_size': 1000000, 'batch_size': 256, 'learning_starts': 5000, 'train_freq': 1, 'tau': 0.005, 'gamma': 0.99, 'checkpoint_freq': 50000} |

### Reward Config

| Parameter | Value |
|-----------|-------|
| native_reward_scale | 1.0 |
| step_penalty | -0.1 |
| finish_bonus | 100.0 |
| crash_threshold_m | 25.0 |
| off_track_patience_steps | 25 |

## Greedy Phase

Best reward: **+984.8**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
| 1389 |   +640.8 | 1000   | timeout      |  |
| 1390 |   +709.7 | 1000   | timeout      |  |
| 1391 |   +796.4 | 1000   | timeout      |  |
| 1392 |   +785.0 | 1000   | timeout      |  |
| 1393 |   +742.5 | 1000   | timeout      |  |
| 1394 |   +766.0 | 1000   | timeout      |  |
| 1395 |   +764.0 | 1000   | timeout      |  |
| 1396 |   +786.6 | 1000   | timeout      |  |
| 1397 |   +789.1 | 1000   | timeout      |  |
| 1398 |   +790.3 | 1000   | timeout      |  |
| 1399 |   +777.0 | 1000   | timeout      |  |
| 1400 |   +934.0 | 830    | finish       |  |
| 1401 |   +968.4 | 658    | finish       |  |
| 1402 |   +754.5 | 1000   | timeout      |  |
| 1403 |   +974.2 | 629    | finish       |  |
| 1404 |   +767.7 | 1000   | timeout      |  |
| 1405 |   +733.5 | 1000   | timeout      |  |
| 1406 |   +785.1 | 1000   | timeout      |  |
| 1407 |   +773.0 | 1000   | timeout      |  |
| 1408 |   +963.4 | 683    | finish       |  |
| 1409 |   +747.9 | 1000   | timeout      |  |
| 1410 |   +718.6 | 1000   | timeout      |  |
| 1411 |   +777.2 | 1000   | timeout      |  |
| 1412 |   +975.0 | 625    | finish       |  |
| 1413 |   +792.3 | 1000   | timeout      |  |
| 1414 |   +793.7 | 1000   | timeout      |  |
| 1415 |   +796.2 | 1000   | timeout      |  |
| 1416 |   +783.4 | 1000   | timeout      |  |
| 1417 |   +977.6 | 612    | finish       |  |
| 1418 |   +736.1 | 1000   | timeout      |  |
| 1419 |   +746.4 | 1000   | timeout      |  |
| 1420 |   +978.4 | 608    | finish       |  |
| 1421 |   +777.3 | 1000   | timeout      |  |
| 1422 |   +964.0 | 680    | finish       |  |
| 1423 |   +771.9 | 1000   | timeout      |  |
| 1424 |   +792.7 | 1000   | timeout      |  |
| 1425 |   +735.2 | 1000   | timeout      |  |
| 1426 |   +760.9 | 1000   | timeout      |  |
| 1427 |   +792.0 | 1000   | timeout      |  |
| 1428 |   +746.5 | 1000   | timeout      |  |
| 1429 |   +769.9 | 1000   | timeout      |  |
| 1430 |   +773.4 | 1000   | timeout      |  |
| 1431 |   +766.3 | 1000   | timeout      |  |
| 1432 |   +738.6 | 1000   | timeout      |  |
| 1433 |   +957.6 | 712    | finish       |  |
| 1434 |   +749.0 | 1000   | timeout      |  |
| 1435 |   +959.0 | 705    | finish       |  |
| 1436 |   +773.9 | 1000   | timeout      |  |
| 1437 |   +714.4 | 1000   | timeout      |  |
| 1438 |   +759.8 | 1000   | timeout      |  |
| 1439 |   +770.2 | 1000   | timeout      |  |
| 1440 |   +775.2 | 1000   | timeout      |  |
| 1441 |   +796.7 | 1000   | timeout      |  |
| 1442 |   +971.2 | 644    | finish       |  |
| 1443 |   +765.2 | 1000   | timeout      |  |
| 1444 |   +747.4 | 1000   | timeout      |  |
| 1445 |   +752.2 | 1000   | timeout      |  |
| 1446 |   +976.6 | 617    | finish       |  |
| 1447 |   +730.9 | 1000   | timeout      |  |
| 1448 |   +984.8 | 576    | finish       | **NEW BEST** |
| 1449 |   +565.9 | 1000   | timeout      |  |
| 1450 |   +781.9 | 1000   | timeout      |  |
| 1451 |   +762.1 | 1000   | timeout      |  |
| 1452 |   +757.0 | 1000   | timeout      |  |
| 1453 |   +786.1 | 1000   | timeout      |  |
| 1454 |   +977.2 | 614    | finish       |  |
| 1455 |   +770.6 | 1000   | timeout      |  |
| 1456 |   +785.0 | 1000   | timeout      |  |
| 1457 |   +788.8 | 1000   | timeout      |  |
| 1458 |   +755.0 | 1000   | timeout      |  |
| 1459 |   +764.3 | 1000   | timeout      |  |
| 1460 |   +793.3 | 1000   | timeout      |  |
| 1461 |   +775.0 | 1000   | timeout      |  |
| 1462 |   +784.2 | 1000   | timeout      |  |
| 1463 |   +792.1 | 1000   | timeout      |  |
| 1464 |   +755.2 | 1000   | timeout      |  |
| 1465 |   +726.9 | 1000   | timeout      |  |
| 1466 |   +789.2 | 1000   | timeout      |  |
| 1467 |   +972.0 | 640    | finish       |  |
| 1468 |   +730.6 | 1000   | timeout      |  |
| 1469 |   +771.2 | 1000   | timeout      |  |
| 1470 |   +774.9 | 1000   | timeout      |  |
| 1471 |   +931.4 | 843    | finish       |  |
| 1472 |   +974.2 | 629    | finish       |  |
| 1473 |   +777.9 | 1000   | timeout      |  |
| 1474 |   +912.2 | 939    | finish       |  |
| 1475 |   +786.3 | 1000   | timeout      |  |
| 1476 |   +783.7 | 1000   | timeout      |  |
| 1477 |   +733.6 | 1000   | timeout      |  |
| 1478 |   +752.4 | 1000   | timeout      |  |
| 1479 |   +755.9 | 1000   | timeout      |  |
| 1480 |   +787.8 | 1000   | timeout      |  |
| 1481 |   +770.6 | 1000   | timeout      |  |
| 1482 |   +787.0 | 1000   | timeout      |  |
| 1483 |   +757.4 | 1000   | timeout      |  |
| 1484 |   +783.2 | 1000   | timeout      |  |
| 1485 |   +760.7 | 1000   | timeout      |  |
| 1486 |   +977.8 | 611    | finish       |  |
| 1487 |   +782.8 | 1000   | timeout      |  |
| 1488 |   +977.0 | 615    | finish       |  |
| 1489 |   +789.7 | 1000   | timeout      |  |
| 1490 |   +789.4 | 1000   | timeout      |  |
| 1491 |   +792.5 | 1000   | timeout      |  |
| 1492 |   +759.3 | 1000   | timeout      |  |
| 1493 |   +760.1 | 1000   | timeout      |  |
| 1494 |   +778.2 | 1000   | timeout      |  |
| 1495 |   +776.7 | 1000   | timeout      |  |
| 1496 |   +782.6 | 1000   | timeout      |  |
| 1497 |   +788.8 | 1000   | timeout      |  |
| 1498 |   +785.2 | 1000   | timeout      |  |
| 1499 |   +781.9 | 1000   | timeout      |  |
| 1500 |   +762.7 | 1000   | timeout      |  |
| 1501 |   +783.5 | 1000   | timeout      |  |
| 1502 |   +769.4 | 1000   | timeout      |  |
| 1503 |   +757.6 | 1000   | timeout      |  |
| 1504 |   +772.8 | 1000   | timeout      |  |
| 1505 |   +974.2 | 629    | finish       |  |
| 1506 |   +766.8 | 1000   | timeout      |  |
| 1507 |   +773.2 | 1000   | timeout      |  |
| 1508 |   +787.1 | 1000   | timeout      |  |
| 1509 |   +788.6 | 1000   | timeout      |  |
| 1510 |   +768.2 | 1000   | timeout      |  |
| 1511 |   +778.4 | 1000   | timeout      |  |
| 1512 |   +741.9 | 1000   | timeout      |  |
| 1513 |   +756.8 | 1000   | timeout      |  |
| 1514 |   +760.7 | 1000   | timeout      |  |
| 1515 |   +972.2 | 639    | finish       |  |
| 1516 |   +971.8 | 641    | finish       |  |
| 1517 |   +726.2 | 1000   | timeout      |  |
| 1518 |   +933.4 | 833    | finish       |  |
| 1519 |   +972.4 | 638    | finish       |  |
| 1520 |   +723.1 | 1000   | timeout      |  |
| 1521 |   +789.1 | 1000   | timeout      |  |
| 1522 |   +965.8 | 671    | finish       |  |
| 1523 |   +785.8 | 1000   | timeout      |  |
| 1524 |   +778.0 | 1000   | timeout      |  |
| 1525 |   +976.8 | 616    | finish       |  |
| 1526 |   +783.2 | 1000   | timeout      |  |
| 1527 |   +977.6 | 612    | finish       |  |
| 1528 |   +721.1 | 1000   | timeout      |  |
| 1529 |   +793.4 | 1000   | timeout      |  |
| 1530 |   +766.2 | 1000   | timeout      |  |
| 1531 |   +773.8 | 1000   | timeout      |  |
| 1532 |   +752.2 | 1000   | timeout      |  |
| 1533 |   +781.3 | 1000   | timeout      |  |
| 1534 |   +791.7 | 1000   | timeout      |  |
| 1535 |   +975.6 | 622    | finish       |  |
## Task Metrics

| Metric | Value |
|--------|-------|
| Best episode return | +984.8 |

## Off-track / Termination

| Off-track metric (`crash_threshold_m = 25.0`) | Value |
|--------|-------|
| Episodes that went off track | 0.0% (0/147 sims) |
| Mean off-track step fraction | 0.0% |

| Termination | Rate |
|---------|------|
| Crash (off track / left playfield) | 0.0% (0/147 sims) |
| Lap finished | 19.7% (29/147 sims) |
| Timeout | 80.3% (118/147 sims) |


![Greedy rewards](greedy_rewards.png)

![Greedy action distribution](greedy_action_dist.png)

![Termination reasons](termination_reasons.png)

## Reward Moving Average

Mean reward over the last 100 episode(s): **+805.1**

Solved threshold: 900 → **not yet solved**

![Reward moving average](reward_moving_average.png)

## Additional Plots

![Reward trajectory](reward_trajectory.png)
