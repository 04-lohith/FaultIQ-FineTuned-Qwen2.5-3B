# FaultIQ: base vs fine-tuned comparison

_Generated 2026-11-26T13:45:29.153420+00:00. Same prompts (chat template, system + user), greedy decoding (temp 0), identical scoring for every model._

## Selection

**Benchmark winner: `run2_r8_lr2e4`.** run2_r8_lr2e4 (rank 8) is within 0.5 pp macro F1 of the leader run3_r32_lr5e5 (rank 32; 0.9634 vs 0.9636), so the smaller adapter wins the tie.

> This overturns the validation-loss winner `run3_r32_lr5e5`. Validation loss ranked run3_r32_lr5e5 first (0.1592 vs 0.1604), but the gap is within noise on 48 validation rows and val loss measures token-level likelihood of the whole JSON (category + free-text reason + confidence), not whether the category is right. On the 124 held-out rows the benchmark task metric is pooled macro F1 0.9634 for run2_r8_lr2e4 vs 0.9636 for run3_r32_lr5e5. run2_r8_lr2e4 (rank 8) is within 0.5 pp macro F1 of the leader run3_r32_lr5e5 (rank 32; 0.9634 vs 0.9636), so the smaller adapter wins the tie.

### Pooled held-out (test + gold, 124 rows)

| model | rank | best val loss | accuracy | macro F1 | weighted F1 | schema valid |
|---|---|---|---|---|---|---|
| base | – | – | 89.5% | 0.891 | 0.892 | 4.8% |
| run1_r16_lr1e4 | 16 | 0.1628 | 90.3% | 0.925 | 0.926 | 95.2% |
| run2_r8_lr2e4 | 8 | 0.1604 | 96.0% | 0.963 | 0.963 | 99.2% |
| run3_r32_lr5e5 | 32 | 0.1592 | 96.0% | 0.964 | 0.963 | 100.0% |

## test

| model | Accuracy | Macro F1 | Weighted F1 | Schema valid | Tokens/s |
|---|---|---|---|---|---|
| base | 93.2% | 0.928 | 0.930 | 1.4% | 53.5 |
| run1_r16_lr1e4 | 93.2% (+0.0pp) | 0.957 (+2.9pp) | 0.959 (+2.9pp) | 93.2% (+91.9pp) | 50.9 (-2.5) |
| run2_r8_lr2e4 | 100.0% (+6.8pp) | 1.000 (+7.2pp) | 1.000 (+7.0pp) | 100.0% (+98.6pp) | 48.3 (-5.2) |
| run3_r32_lr5e5 | 100.0% (+6.8pp) | 1.000 (+7.2pp) | 1.000 (+7.0pp) | 100.0% (+98.6pp) | 45.5 (-8.0) |

**Per-class F1** (P / R in parentheses)

| class | base | run1_r16_lr1e4 | run2_r8_lr2e4 | run3_r32_lr5e5 |
|---|---|---|---|---|
| Authentication failure | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |
| Database connection failure | 0.78 (1.00/0.64) | 0.78 (1.00/0.64) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |
| Memory exhaustion | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |
| Network timeout | 0.86 (0.75/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |
| Configuration error | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |

**Confusion matrices** (rows = true, cols = predicted)

_base_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 15 | · | · | · | · | · |
| **DB** | · | 9 | · | 5 | · | · |
| **Mem** | · | · | 15 | · | · | · |
| **Net** | · | · | · | 15 | · | · |
| **Conf** | · | · | · | · | 15 | · |

_run1_r16_lr1e4_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 15 | · | · | · | · | · |
| **DB** | · | 9 | · | · | · | 5 |
| **Mem** | · | · | 15 | · | · | · |
| **Net** | · | · | · | 15 | · | · |
| **Conf** | · | · | · | · | 15 | · |

_run2_r8_lr2e4_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 15 | · | · | · | · | · |
| **DB** | · | 14 | · | · | · | · |
| **Mem** | · | · | 15 | · | · | · |
| **Net** | · | · | · | 15 | · | · |
| **Conf** | · | · | · | · | 15 | · |

_run3_r32_lr5e5_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 15 | · | · | · | · | · |
| **DB** | · | 14 | · | · | · | · |
| **Mem** | · | · | 15 | · | · | · |
| **Net** | · | · | · | 15 | · | · |
| **Conf** | · | · | · | · | 15 | · |

**Wins / regressions: `run2_r8_lr2e4` vs base**: 5 wins, 0 regressions

<details><summary>Wins (base wrong → fine-tuned right): 5</summary>

- **#27**: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2025-11-03T13:47:30Z [anomod/TT] service=nacosdb-mysql \| level=WARN \| msg=Readiness probe failed: xenon.go:49: unexpected error: get.client.error[dial tcp: lookup nacosdb-mysql-2.nacosdb-mysql.default on <IP>:53: no su…`
  - fine-tuned reason: nacosdb-mysql's MySQL backend did not answer on port 53, so xenon could not connect.
- **#30**: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2025-11-03T14:09:54Z [anomod/TT] service=nacosdb-mysql \| level=WARN \| msg=Readiness probe failed: xenon.go:49: unexpected error: get.client.error[dial tcp: lookup nacosdb-mysql-0.nacosdb-mysql.default on <IP>:53: no su…`
  - fine-tuned reason: nacosdb-mysql's MySQL backend did not answer on port 53, so xenon could not open a connection.
- **#36**: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2025-11-03T17:37:38Z [anomod/TT] service=nacosdb-mysql \| level=WARN \| msg=Readiness probe failed: xenon.go:49: unexpected error: get.client.error[dial tcp: lookup nacosdb-mysql-1.nacosdb-mysql.default on <IP>:53: no su…`
  - fine-tuned reason: nacosdb-mysql's MySQL backend did not answer on port 53, so xenon could not reach it.
- **#48**: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2025-11-03T14:42:24Z [anomod/TT] service=nacosdb-mysql \| level=WARN \| msg=Readiness probe failed: xenon.go:49: unexpected error: get.client.error[dial tcp: lookup nacosdb-mysql-2.nacosdb-mysql.default on <IP>:53: no su…`
  - fine-tuned reason: nacosdb-mysql's MySQL backend did not answer on port 53, so xenon could not connect.
- **#63**: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2025-11-03T15:06:26Z [anomod/TT] service=nacosdb-mysql \| level=WARN \| msg=Readiness probe failed: xenon.go:49: unexpected error: get.client.error[dial tcp: lookup nacosdb-mysql-1.nacosdb-mysql.default on <IP>:53: no su…`
  - fine-tuned reason: nacosdb-mysql's MySQL backend did not answer on port 53, so xenon could not reach it.

</details>


## gold_benchmark

| model | Accuracy | Macro F1 | Weighted F1 | Schema valid | Tokens/s |
|---|---|---|---|---|---|
| base | 84.0% | 0.834 | 0.834 | 10.0% | 50.4 |
| run1_r16_lr1e4 | 86.0% (+2.0pp) | 0.875 (+4.1pp) | 0.875 (+4.1pp) | 98.0% (+88.0pp) | 48.8 (-1.6) |
| run2_r8_lr2e4 | 90.0% (+6.0pp) | 0.908 (+7.4pp) | 0.908 (+7.4pp) | 98.0% (+88.0pp) | 48.2 (-2.2) |
| run3_r32_lr5e5 | 90.0% (+6.0pp) | 0.908 (+7.5pp) | 0.908 (+7.5pp) | 100.0% (+90.0pp) | 42.0 (-8.4) |

**Per-class F1** (P / R in parentheses)

| class | base | run1_r16_lr1e4 | run2_r8_lr2e4 | run3_r32_lr5e5 |
|---|---|---|---|---|
| Authentication failure | 0.91 (0.83/1.00) | 0.78 (0.88/0.70) | 0.84 (0.89/0.80) | 0.84 (0.89/0.80) |
| Database connection failure | 0.67 (1.00/0.50) | 0.89 (1.00/0.80) | 0.89 (1.00/0.80) | 0.95 (1.00/0.90) |
| Memory exhaustion | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) | 1.00 (1.00/1.00) |
| Network timeout | 0.77 (0.62/1.00) | 0.91 (0.83/1.00) | 0.91 (0.83/1.00) | 0.95 (0.91/1.00) |
| Configuration error | 0.82 (1.00/0.70) | 0.80 (0.80/0.80) | 0.90 (0.90/0.90) | 0.80 (0.80/0.80) |

**Accuracy by trap type**

| trap type | base | run1_r16_lr1e4 | run2_r8_lr2e4 | run3_r32_lr5e5 |
|---|---|---|---|---|
| Boundary Trap | 70% | 90% | 95% | 90% |
| Implicit Clue | 93% | 80% | 80% | 87% |
| Multi-line Cloud Log | 93% | 87% | 93% | 93% |

**Confusion matrices** (rows = true, cols = predicted)

_base_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 10 | · | · | · | · | · |
| **DB** | · | 5 | · | 5 | · | · |
| **Mem** | · | · | 10 | · | · | · |
| **Net** | · | · | · | 10 | · | · |
| **Conf** | 2 | · | · | 1 | 7 | · |

_run1_r16_lr1e4_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 7 | · | · | 1 | 2 | · |
| **DB** | · | 8 | · | 1 | · | 1 |
| **Mem** | · | · | 10 | · | · | · |
| **Net** | · | · | · | 10 | · | · |
| **Conf** | 1 | · | · | · | 8 | 1 |

_run2_r8_lr2e4_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 8 | · | · | 1 | 1 | · |
| **DB** | · | 8 | · | 1 | · | 1 |
| **Mem** | · | · | 10 | · | · | · |
| **Net** | · | · | · | 10 | · | · |
| **Conf** | 1 | · | · | · | 9 | · |

_run3_r32_lr5e5_

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | 8 | · | · | · | 2 | · |
| **DB** | · | 9 | · | 1 | · | · |
| **Mem** | · | · | 10 | · | · | · |
| **Net** | · | · | · | 10 | · | · |
| **Conf** | 1 | · | · | · | 8 | 1 |

**Wins / regressions: `run2_r8_lr2e4` vs base**: 6 wins, 3 regressions

<details><summary>Wins (base wrong → fine-tuned right): 6</summary>

- **#1** · Boundary Trap: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `2026-03-04T09:12:44.218Z level=error service=order-svc msg="startup db ping failed" err="failed to connect to `host=<IP> user=orders database=orders`: dial error (dial tcp <IP>:5432: i/o timeout)" attempt=3/5`
  - fine-tuned reason: order-svc timed out opening a TCP connection to the MySQL server on port 5432.
- **#2** · Boundary Trap: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `pymongo.errors.ServerSelectionTimeoutError: <IP>:27017: timed out (configured timeouts: socketTimeoutMS: 20000.0ms, connectTimeoutMS: 20000.0ms), Timeout: 30s, Topology Description: <TopologyDescription id: <UUID>, topol…`
  - fine-tuned reason: The MongoDB connection timed out because no server responded within the configured connect or socket timeout.
- **#3** · Boundary Trap: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `[ioredis] Unhandled error event: Error: connect ETIMEDOUT
    at Socket.<anonymous> (/srv/app/node_modules/ioredis/built/Redis.js:170:41) {errorno: 'ETIMEDOUT', code: 'ETIMEDOUT', syscall: 'connect', host: 'sessions-cach…`
  - fine-tuned reason: ioredis could not open a TCP connection to the Redis server on port 6379 within the connection timeout.
- **#4** · Boundary Trap: true **Database connection failure**, base → Network timeout, fine-tuned → Database connection failure
  - log: `HikariPool-2 - Exception during pool initialization.
com.mysql.cj.jdbc.exceptions.CommunicationsException: Communications link failure
The last packet sent successfully to the server was 0 milliseconds ago. The driver ha…`
  - fine-tuned reason: HikariCP could not open a socket to MySQL Server on port 3306 within the connection attempt timeout.
- **#21** · Boundary Trap: true **Configuration error**, base → Authentication failure, fine-tuned → Configuration error
  - log: `botocore.exceptions.ClientError: An error occurred (AccessDenied) when calling the PutObject operation: Access Denied \| bucket=invoices-archive sse=aws:kms kms_key_id=arn:aws:kms:us-east-1:<ACCOUNT_ID>:key/<UUID> \| kms…`
  - fine-tuned reason: The calling principal lacks an IAM/resource policy grant for invoices-archive:PutObject.
- **#30** · Multi-line Cloud Log: true **Configuration error**, base → Network timeout, fine-tuned → Configuration error
  - log: `Name:         orders-api-<POD_ID>
Namespace:    prod
Status:       Pending
Containers:
  api:
    State:       Waiting
      Reason:    ContainerCreating
Events:
  Normal   Scheduled    3m                default-schedule…`
  - fine-tuned reason: The kubelet timed out waiting for tls-certs to be mounted.

</details>

<details><summary>Regressions (base right → fine-tuned wrong): 3</summary>

- **#7** · Implicit Clue: true **Database connection failure**, base → Database connection failure, fine-tuned → INVALID
  - log: `2026-02-11 04:02:55.871 UTC [8] LOG S-<RESOURCE_ID>: payments/app_rw@<IP>:5432 closing because: connect failed (age=0s) \| stats: 0 xacts/s, 0 queries/s, avg wait 29873214 us`
- **#36** · Implicit Clue: true **Authentication failure**, base → Authentication failure, fine-tuned → Network timeout
  - log: `krb5kdc[<PID>](info): TGS_REQ (2 etypes {aes256-cts-hmac-sha1-96(18), aes128-cts-hmac-sha1-96(17)}) <IP>: PROCESS_TGS: authtime 0, svc-hdfs@CORP.EXAMPLE for HTTP/namenode.corp.example@CORP.EXAMPLE, Ticket expired`
  - fine-tuned reason: krb5kdc returned a TGS_REQ with expired authtime.
- **#40** · Multi-line Cloud Log: true **Authentication failure**, base → Authentication failure, fine-tuned → Configuration error
  - log: `Name:         reports-cron-<POD_ID>
Namespace:    analytics
Status:       Pending
Containers:
  job:
    Image:       <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/reports:2026.02.3
    State:       Waiting
      Reason: …`
  - fine-tuned reason: The kubelet could not pull reports:2026.02.3 because the pod's authorization token expired.

</details>

