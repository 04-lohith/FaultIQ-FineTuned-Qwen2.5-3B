#!/usr/bin/env python3
"""Write mlx_data/gold_benchmark.jsonl: 50 handcrafted adversarial eval examples (10 per category).

Per category: 4 boundary traps, 3 implicit clues, 3 multi-line / noisy cloud logs. The labels are
assigned from the evidence inside each log (root cause, not surface symptom). Trap types live in a
sidecar, mlx_data/gold_benchmark_meta.jsonl, so the benchmark file keeps the exact mlx-lm schema.
Eval-only: never train on these rows.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mlx_splits import CATEGORIES, KEYS, SYSTEM  # noqa: E402  (same system prompt as the splits)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "mlx_data" / "gold_benchmark.jsonl"
META = ROOT / "mlx_data" / "gold_benchmark_meta.jsonl"
SPLITS = [ROOT / "mlx_data" / f"{n}.jsonl" for n in ("train", "valid", "test")]

AUTH, DB, MEM, NET, CFG = CATEGORIES
BT, IC, ML = "Boundary Trap", "Implicit Clue", "Multi-line Cloud Log"

# (trap_type, category, log_text, reason, confidence)
GOLD = [
    # ======================================================== Database connection failure
    (BT, DB, '2026-03-04T09:12:44.218Z level=error service=order-svc msg="startup db ping failed" err="failed to connect to `host=<IP> user=orders database=orders`: dial error (dial tcp <IP>:5432: i/o timeout)" attempt=3/5',
     "The i/o timeout is on a dial to PostgreSQL port 5432 during the DB ping, so the database connection itself failed.", 0.92),
    (BT, DB, "pymongo.errors.ServerSelectionTimeoutError: <IP>:27017: timed out (configured timeouts: socketTimeoutMS: 20000.0ms, connectTimeoutMS: 20000.0ms), Timeout: 30s, Topology Description: <TopologyDescription id: <UUID>, topology_type: Unknown, servers: [<ServerDescription ('<IP>', 27017) server_type: Unknown, rtt: None, error=NetworkTimeout('<IP>:27017: timed out')>]>",
     "The MongoDB driver could not select any server on port 27017, so the app has no database connection.", 0.94),
    (BT, DB, "[ioredis] Unhandled error event: Error: connect ETIMEDOUT\n    at Socket.<anonymous> (/srv/app/node_modules/ioredis/built/Redis.js:170:41) {errorno: 'ETIMEDOUT', code: 'ETIMEDOUT', syscall: 'connect', host: 'sessions-cache.<RESOURCE_ID>.cache.amazonaws.com', port: 6379}",
     "The ETIMEDOUT is the ioredis client failing to connect to its Redis datastore on port 6379.", 0.90),
    (BT, DB, "HikariPool-2 - Exception during pool initialization.\ncom.mysql.cj.jdbc.exceptions.CommunicationsException: Communications link failure\nThe last packet sent successfully to the server was 0 milliseconds ago. The driver has not received any packets from the server.\nCaused by: java.net.SocketTimeoutException: Connect timed out (<IP>:3306)",
     "HikariCP could not open its initial JDBC connections because the socket connect to MySQL on 3306 timed out.", 0.93),
    (IC, DB, "2026-02-11 03:14:07.552 UTC [8] LOG S-<RESOURCE_ID>: orders/app_rw@<IP>:5432 closing because: server conn crashed? (age=4s)",
     "PgBouncer saw its backend PostgreSQL server connection drop unexpectedly, breaking pooled DB sessions.", 0.84),
    (IC, DB, "2026-02-11 03:44:19.004 UTC [8] LOG C-<RESOURCE_ID>: ledger/app@<IP>:40912 closing because: client_idle_timeout (age=1800s) | ledger-worker next query on reused socket: SSL connection has been closed unexpectedly",
     "PgBouncer closed the worker's idle pooled connection, so its next query hit a dead database socket.", 0.80),
    (IC, DB, "2026-02-11 04:02:55.871 UTC [8] LOG S-<RESOURCE_ID>: payments/app_rw@<IP>:5432 closing because: connect failed (age=0s) | stats: 0 xacts/s, 0 queries/s, avg wait 29873214 us",
     "PgBouncer cannot open server connections to PostgreSQL, so clients are queueing with no database backend.", 0.86),
    (ML, DB, "***************************\nAPPLICATION FAILED TO START\n***************************\norg.springframework.beans.factory.BeanCreationException: Error creating bean with name 'entityManagerFactory' defined in class path resource [org/springframework/boot/autoconfigure/orm/jpa/HibernateJpaConfiguration.class]\n\tat org.springframework.beans.factory.support.AbstractAutowireCapableBeanFactory.initializeBean(AbstractAutowireCapableBeanFactory.java:1786)\nCaused by: org.hibernate.service.spi.ServiceException: Unable to create requested service [org.hibernate.engine.jdbc.env.spi.JdbcEnvironment]\n\tat org.hibernate.service.internal.AbstractServiceRegistryImpl.createService(AbstractServiceRegistryImpl.java:276)\nCaused by: org.postgresql.util.PSQLException: Connection to <IP>:5432 refused. Check that the hostname and port are correct and that the postmaster is accepting TCP/IP connections.\n\tat org.postgresql.core.v3.ConnectionFactoryImpl.openConnectionImpl(ConnectionFactoryImpl.java:342)",
     "The root cause under the bean-creation errors is PostgreSQL refusing the connection on 5432.", 0.95),
    (ML, DB, "Name:             billing-api-<POD_ID>\nNamespace:        payments\nStatus:           Running\nContainers:\n  api:\n    State:          Waiting\n      Reason:       CrashLoopBackOff\n    Last State:     Terminated\n      Reason:       Error\n      Exit Code:    1\n    Restart Count:  9\nEvents:\n  Warning  BackOff  2m (x41 over 12m)  kubelet  Back-off restarting failed container api\n--- kubectl logs --previous (tail) ---\ndjango.db.utils.OperationalError: connection to server at \"billing-db.<RESOURCE_ID>.eu-west-1.rds.amazonaws.com\" (<IP>), port 5432 failed: Connection timed out\n\tIs the server running on that host and accepting TCP/IP connections?",
     "The crash loop is caused by Django failing to connect to its RDS PostgreSQL database on startup.", 0.93),
    (ML, DB, "[2026-01-29 22:10:31,117: ERROR/ForkPoolWorker-3] Task reports.rebuild_index[<UUID>] raised unexpected: Retry in 60s\nTraceback (most recent call last):\n  File \"/usr/local/lib/python3.12/site-packages/celery/app/trace.py\", line 453, in trace_task\n    R = retval = fun(*args, **kwargs)\n  File \"/app/reports/tasks.py\", line 88, in rebuild_index\n    for doc in coll.find({\"stale\": True}, batch_size=500):\n  File \"/usr/local/lib/python3.12/site-packages/pymongo/cursor.py\", line 1264, in next\n    if len(self.__data) or self._refresh():\npymongo.errors.AutoReconnect: <IP>:27017: [Errno 104] Connection reset by peer (configured timeouts: socketTimeoutMS: 20000.0ms)",
     "The Celery retry was triggered by the MongoDB connection on 27017 being reset mid-cursor.", 0.89),

    # ======================================================== Network timeout
    (BT, NET, 'h2 2026-03-02T17:41:09.623Z app/storefront-alb/<RESOURCE_ID> <IP>:51234 <IP>:8080 0.001 -1 -1 504 - 812 202 "GET https://shop.example.com:443/api/v2/recommendations HTTP/2.0" "Mozilla/5.0" ECDHE-RSA-AES128-GCM-SHA256 TLSv1.2 targetgroup/recs-tg/<RESOURCE_ID> "Root=1-<UUID>" "shop.example.com" "-" 0 2026-03-02T17:40:09.622Z "forward" "-" "-" "<IP>:8080" "-" "-" "-"',
     "The ALB returned 504 with target_processing_time -1 after 60s, so the recommendations target never answered in time.", 0.90),
    (BT, NET, "[ERROR] plugin/errors: 2 api.partner-bank.example. A: read udp <IP>:46031-><IP>:53: i/o timeout",
     "CoreDNS timed out waiting for the upstream resolver on port 53 while forwarding an external lookup.", 0.93),
    (BT, NET, "[2026-03-02 11:04:18.552][31][warning][router] [source/common/router/router.cc:1107] [C4821][S1189] upstream request timeout; cluster=outbound|8080||inventory.prod.svc.cluster.local route=default timeout=15s",
     "The Envoy sidecar timed out an HTTP request to the inventory service after its 15s route timeout.", 0.94),
    (BT, NET, "checkout-svc: failed to reserve stock: rpc error: code = DeadlineExceeded desc = context deadline exceeded (method=/inventory.v1.InventoryService/Reserve, peer=inventory.prod.svc.cluster.local:50051, elapsed=2.0004s)",
     "A gRPC call between microservices exceeded its 2s deadline.", 0.95),
    (IC, NET, "tls client: sent ClientHello to <IP>:443 (SNI=api.partner.example, TLSv1.3, 3 key shares); no ServerHello received after 10.000s; handshake abandoned, retrying via secondary endpoint",
     "The TLS handshake stalled with no ServerHello, meaning the remote endpoint never responded on the network path.", 0.83),
    (IC, NET, "kernel: ledger-sync[<PID>]: SYN to <IP>:8443 retransmitted 6 times (1s,2s,4s,8s,16s,32s); socket left SYN_SENT; connect() gave up after 63s",
     "The TCP SYN was never acknowledged, so the connection attempt to the remote host timed out at the network layer.", 0.86),
    (IC, NET, "mtr --report payments-gw.internal (<IP>): hop 4 <IP> Loss% 0.0 | hop 5 ??? Loss% 100.0 | hop 6-9 ??? | http client: POST https://payments-gw.internal/v1/charge abandoned after 30000 ms, 0 bytes received",
     "Packets stop at hop 5 and the HTTP call received no bytes in 30s, pointing to a network path timeout.", 0.81),
    (ML, NET, "com.netflix.hystrix.exception.HystrixRuntimeException: PricingClient#quote(QuoteRequest) failed and no fallback available.\n\tat com.netflix.hystrix.AbstractCommand$22.call(AbstractCommand.java:822)\n\tat rx.internal.operators.OperatorOnErrorResumeNextViaFunction$4.onError(OperatorOnErrorResumeNextViaFunction.java:140)\nCaused by: feign.RetryableException: Read timed out executing POST http://pricing/v1/quote\n\tat feign.FeignException.errorExecuting(FeignException.java:249)\nCaused by: java.net.SocketTimeoutException: Read timed out\n\tat java.base/sun.nio.ch.NioSocketImpl.timedRead(NioSocketImpl.java:288)",
     "Under the Hystrix wrapper, the root cause is a socket read timeout calling the pricing service.", 0.92),
    (ML, NET, "Traceback (most recent call last):\n  File \"/app/sync/warehouse.py\", line 141, in push_batch\n    resp = session.post(PARTNER_URL, json=batch, timeout=(5, 30))\n  File \"/usr/local/lib/python3.11/site-packages/requests/adapters.py\", line 507, in send\n    raise ConnectTimeout(e, request=request)\nrequests.exceptions.ConnectTimeout: HTTPSConnectionPool(host='api.partner.example', port=443): Max retries exceeded with url: /v2/ingest (Caused by ConnectTimeoutError(<urllib3.connection.HTTPSConnection object at <UUID>>, 'Connection to api.partner.example timed out. (connect timeout=5)'))",
     "The warehouse sync failed because the HTTPS connect to the partner API on 443 timed out.", 0.95),
    (ML, NET, "START RequestId: <UUID> Version: $LATEST\n[INFO] 2026-02-20T08:15:02.114Z <UUID> publishing 42 order events\n[ERROR] 2026-02-20T08:15:12.140Z <UUID> EndpointConnectionError\nTraceback (most recent call last):\n  File \"/var/task/handler.py\", line 37, in handler\n    sns.publish(TopicArn=TOPIC_ARN, Message=json.dumps(evt))\nbotocore.exceptions.ConnectTimeoutError: Connect timeout on endpoint URL: \"https://sns.us-east-1.amazonaws.com/\"\nEND RequestId: <UUID>\nREPORT RequestId: <UUID> Duration: 10031.55 ms Billed Duration: 10032 ms Memory Size: 256 MB Max Memory Used: 88 MB",
     "The Lambda could not reach the SNS endpoint before the connect timeout (memory use was normal).", 0.90),

    # ======================================================== Configuration error
    (BT, CFG, "botocore.exceptions.ClientError: An error occurred (AccessDenied) when calling the PutObject operation: Access Denied | bucket=invoices-archive sse=aws:kms kms_key_id=arn:aws:kms:us-east-1:<ACCOUNT_ID>:key/<UUID> | kms.DescribeKey -> NotFoundException: Key 'arn:aws:kms:us-east-1:<ACCOUNT_ID>:key/<UUID>' does not exist",
     "The 403 comes from the upload being configured with a KMS key ARN that does not exist, not from bad credentials.", 0.86),
    (BT, CFG, "deploy step update-trust-policy: An error occurred (MalformedPolicyDocument) when calling the UpdateAssumeRolePolicy operation: Syntax error at position (7,5) | follow-up: sts:AssumeRoleWithWebIdentity AccessDenied for role payments-irsa (trust policy still lacks the OIDC provider principal)",
     "The AccessDenied follows a failed deploy of a malformed IAM trust policy, so the role is misconfigured.", 0.85),
    (BT, CFG, 'nginx: [emerg] SSL_CTX_set_cipher_list("ECDHE-RSA-AES256-GCM-SHA384:!aNULL:RC4-SHA-LEGACY") failed (SSL: error:0A0000B9:SSL routines::no cipher match)',
     "NGINX refused to start because the configured ssl_ciphers list matches no supported cipher.", 0.95),
    (BT, CFG, 'apigw prod: GET /prod/v1/order -> 403 {"message":"Missing Authentication Token"} | stage prod deployed resources: /v1/orders, /v1/orders/{id}',
     "API Gateway's 'Missing Authentication Token' 403 here means the requested route is not defined in the deployed stage.", 0.84),
    (IC, CFG, "Warning  Failed  12s (x4 over 41s)  kubelet  Error: configmap \"checkout-flags\" not found",
     "The pod references a ConfigMap that does not exist, so the container cannot be created.", 0.94),
    (IC, CFG, "Warning  Failed  8s (x3 over 30s)  kubelet  Error: couldn't find key DATABASE_URL in Secret prod/orders-env",
     "The pod spec references a key missing from the Secret; no database connection was ever attempted.", 0.93),
    (IC, CFG, 'Error: failed to create containerd task: failed to create shim task: OCI runtime create failed: runc create failed: unable to start container process: exec: "/app/entrypoint.sh": permission denied: unknown',
     "The image's entrypoint is not executable, which is a build/packaging misconfiguration rather than an auth failure.", 0.85),
    (ML, CFG, '{\n  "eventVersion": "1.08",\n  "userIdentity": {"type": "AssumedRole", "arn": "arn:aws:sts::<ACCOUNT_ID>:assumed-role/ci-deployer/gha-run", "accountId": "<ACCOUNT_ID>"},\n  "eventTime": "2026-02-14T10:22:31Z",\n  "eventSource": "lambda.amazonaws.com",\n  "eventName": "CreateFunction20150331",\n  "awsRegion": "us-east-1",\n  "sourceIPAddress": "<IP>",\n  "errorCode": "InvalidParameterValueException",\n  "errorMessage": "The role defined for the function cannot be assumed by Lambda.",\n  "requestParameters": {"functionName": "orders-export", "role": "arn:aws:iam::<ACCOUNT_ID>:role/orders-export-role"}\n}',
     "Lambda cannot assume the execution role because its trust policy does not allow lambda.amazonaws.com.", 0.88),
    (ML, CFG, "***************************\nAPPLICATION FAILED TO START\n***************************\n\nDescription:\n\nFailed to bind properties under 'spring.datasource.hikari.maximum-pool-size' to int:\n\n    Property: spring.datasource.hikari.maximum-pool-size\n    Value: \"twenty\"\n    Origin: System Environment Property \"SPRING_DATASOURCE_HIKARI_MAXIMUMPOOLSIZE\"\n    Reason: failed to convert java.lang.String to int (caused by java.lang.NumberFormatException: For input string: \"twenty\")\n\nAction:\n\nUpdate your application's configuration",
     "Startup failed binding a non-numeric pool-size setting; the database was never contacted.", 0.95),
    (ML, CFG, "Name:         orders-api-<POD_ID>\nNamespace:    prod\nStatus:       Pending\nContainers:\n  api:\n    State:       Waiting\n      Reason:    ContainerCreating\nEvents:\n  Normal   Scheduled    3m                default-scheduler  Successfully assigned prod/orders-api-<POD_ID> to ip-<IP>.ec2.internal\n  Warning  FailedMount  52s (x9 over 3m)  kubelet            MountVolume.SetUp failed for volume \"tls-certs\" : secret \"orders-tls\" not found\n  Warning  FailedMount  40s               kubelet            Unable to attach or mount volumes: unmounted volumes=[tls-certs], unattached volumes=[tls-certs kube-api-access-<RESOURCE_ID>]: timed out waiting for the condition",
     "The pod is stuck because it mounts a Secret that does not exist; the 'timed out' is a downstream symptom.", 0.91),

    # ======================================================== Authentication failure
    (BT, AUTH, "botocore.exceptions.ClientError: An error occurred (ExpiredToken) when calling the GetObject operation: The provided token has expired. (credential source: assumed-role session, issued 2026-03-01T06:00:00Z, duration 3600s)",
     "The S3 call was rejected because the temporary STS session token had expired.", 0.96),
    (BT, AUTH, 'auth-gw: 401 Unauthorized: jwt verification failed: kid "2026-03-rot" not found in JWKS https://auth.example.com/.well-known/jwks.json (cached kids: ["2025-12-rot","2025-09-rot"])',
     "The token was signed with a key ID the verifier does not trust, so the credential was rejected.", 0.90),
    (BT, AUTH, 'POST https://oauth2.googleapis.com/token -> 400 {"error": "invalid_grant", "error_description": "Token has been expired or revoked."} (grant_type=refresh_token, client=reporting-sync)',
     "The OAuth refresh token is revoked or expired, so the service cannot obtain new access tokens.", 0.95),
    (BT, AUTH, "An error occurred (InvalidAccessKeyId) when calling the ListObjectsV2 operation: The AWS Access Key Id you provided does not exist in our records.",
     "The request was signed with an access key ID that does not exist, so AWS rejected the credentials.", 0.97),
    (IC, AUTH, '2026-02-27 06:41:12.009 UTC [2214] etl_writer@warehouse FATAL:  server rejected SCRAM-SHA-256 client-final-message for role "etl_writer": ClientProof does not match StoredKey',
     "The connection reached PostgreSQL but the SCRAM proof did not match, meaning the role's password is wrong.", 0.86),
    (IC, AUTH, "krb5kdc[<PID>](info): TGS_REQ (2 etypes {aes256-cts-hmac-sha1-96(18), aes128-cts-hmac-sha1-96(17)}) <IP>: PROCESS_TGS: authtime 0, svc-hdfs@CORP.EXAMPLE for HTTP/namenode.corp.example@CORP.EXAMPLE, Ticket expired",
     "The Kerberos KDC refused a service ticket because the client's TGT had expired.", 0.88),
    (IC, AUTH, "javax.security.auth.login.LoginException: Checksum failed (Mechanism level: GSSHeader did not find the right tag) while logging in principal svc-etl@CORP.EXAMPLE from keytab /etc/security/keytabs/etl.keytab",
     "The Kerberos login failed its checksum, typically because the keytab key no longer matches the principal's password.", 0.80),
    (ML, AUTH, '{\n  "eventVersion": "1.08",\n  "userIdentity": {"type": "Unknown", "accessKeyId": "<ACCESS_KEY>"},\n  "eventTime": "2026-02-09T23:57:14Z",\n  "eventSource": "sts.amazonaws.com",\n  "eventName": "GetCallerIdentity",\n  "awsRegion": "us-east-1",\n  "sourceIPAddress": "<IP>",\n  "userAgent": "aws-cli/2.15.30 Python/3.11.8",\n  "errorCode": "InvalidClientTokenId",\n  "errorMessage": "The security token included in the request is invalid.",\n  "requestParameters": null\n}',
     "STS rejected the caller's security token as invalid, so the credentials themselves are bad.", 0.96),
    (ML, AUTH, "org.springframework.security.oauth2.server.resource.InvalidBearerTokenException: An error occurred while attempting to decode the Jwt: Jwt expired at 2026-03-04T08:00:00Z\n\tat org.springframework.security.oauth2.server.resource.authentication.JwtAuthenticationProvider.getJwt(JwtAuthenticationProvider.java:103)\n\tat org.springframework.security.authentication.ProviderManager.authenticate(ProviderManager.java:182)\n\tat org.springframework.security.web.authentication.AuthenticationFilter.doFilterInternal(AuthenticationFilter.java:124)\nCaused by: org.springframework.security.oauth2.jwt.JwtValidationException: An error occurred while attempting to decode the Jwt: Jwt expired at 2026-03-04T08:00:00Z\n\tat org.springframework.security.oauth2.jwt.NimbusJwtDecoder.validateJwt(NimbusJwtDecoder.java:189)",
     "The bearer token presented to the API had expired, so authentication was rejected.", 0.94),
    (ML, AUTH, "Name:         reports-cron-<POD_ID>\nNamespace:    analytics\nStatus:       Pending\nContainers:\n  job:\n    Image:       <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/reports:2026.02.3\n    State:       Waiting\n      Reason:    ImagePullBackOff\nEvents:\n  Normal   Pulling  2m (x4 over 4m)  kubelet  Pulling image \"<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/reports:2026.02.3\"\n  Warning  Failed   2m (x4 over 4m)  kubelet  Failed to pull image: rpc error: code = Unknown desc = failed to authorize: failed to fetch oauth token: unexpected status: 403 Forbidden: Your authorization token has expired. Reauthenticate and try again.\n  Normal   BackOff  30s (x9 over 4m) kubelet  Back-off pulling image",
     "The image pull failed because the ECR registry authorization token had expired.", 0.92),

    # ======================================================== Memory exhaustion
    (BT, MEM, "[2026-02-18 13:07:44,903: ERROR/MainProcess] Process 'ForkPoolWorker-7' pid:<PID> exited with 'signal 9 (SIGKILL)' | preceding: OSError: [Errno 12] Cannot allocate memory (fork of child process failed) | task images.resize[<UUID>] aborted mid-request; client received 502",
     "The worker died from ENOMEM and SIGKILL; the 502 is only the downstream symptom.", 0.91),
    (BT, MEM, "ReplyError: OOM command not allowed when used memory > 'maxmemory'. command=SETEX args=[session:<UUID>, 3600, ...] | POST /login -> 500 (session could not be stored)",
     "The login failure is caused by Redis being at maxmemory and refusing writes, not by bad credentials.", 0.93),
    (BT, MEM, 'Liveness probe failed: Get "http://<IP>:8080/actuator/health": context deadline exceeded | container stderr: Exception in thread "http-nio-8080-exec-14" java.lang.OutOfMemoryError: GC overhead limit exceeded',
     "The health check lag is caused by the JVM thrashing in GC on an exhausted heap, not by the network.", 0.89),
    (BT, MEM, "ALB 502 for GET /api/reports/export | container log: FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory\n 1: 0xb8a1f0 node::Abort() [node]\n 2: 0xa98bdd node::FatalError(char const*, char const*) [node]",
     "The 502 comes from the Node.js process aborting after its V8 heap was exhausted.", 0.94),
    (IC, MEM, "oom_reaper: reaped process <PID> (python3), now anon-rss:0kB, file-rss:0kB, shmem-rss:0kB",
     "The kernel OOM reaper reclaimed a python3 process's memory, meaning it was killed for exhausting memory.", 0.88),
    (IC, MEM, "systemd[1]: ingest-worker.service: A process of this unit has been killed by the OOM killer.\nsystemd[1]: ingest-worker.service: Failed with result 'oom-kill'.",
     "systemd reports the ingest worker was killed by the kernel OOM killer.", 0.95),
    (IC, MEM, "cat /sys/fs/cgroup/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod<UUID>.slice/cri-containerd-<UUID>.scope/memory.events -> low 0 high 18342 max 912 oom 7 oom_kill 7",
     "The cgroup's memory.events show it repeatedly hit memory.max with 7 OOM kills.", 0.82),
    (ML, MEM, "Name:             search-indexer-<POD_ID>\nNamespace:        platform\nContainers:\n  indexer:\n    Limits:\n      memory:  2Gi\n    State:          Running\n      Started:      Mon, 02 Mar 2026 09:14:51 +0000\n    Last State:     Terminated\n      Reason:       OOMKilled\n      Exit Code:    137\n      Started:      Mon, 02 Mar 2026 09:02:10 +0000\n      Finished:     Mon, 02 Mar 2026 09:14:49 +0000\n    Restart Count:  6\nEvents:\n  Warning  Unhealthy  14m (x3 over 15m)  kubelet  Readiness probe failed: Get \"http://<IP>:9200/_ready\": dial tcp <IP>:9200: connect: connection refused\n  Normal   Pulled     13m (x7 over 2h)   kubelet  Container image already present on machine",
     "Last State shows the indexer was OOMKilled at its 2Gi limit; the probe refusals happened while it restarted.", 0.94),
    (ML, MEM, "2026-02-25 16:42:07.311 ERROR 1 --- [ntainer#0-0-C-1] o.s.k.l.KafkaMessageListenerContainer : Error handler threw an exception\norg.springframework.kafka.listener.ListenerExecutionFailedException: Listener method 'public void com.example.orders.OrderEventsListener.onBatch(java.util.List)' threw exception\n\tat org.springframework.kafka.listener.KafkaMessageListenerContainer$ListenerConsumer.decorateException(KafkaMessageListenerContainer.java:2925)\nCaused by: java.util.concurrent.CompletionException: java.lang.OutOfMemoryError: Java heap space\n\tat java.base/java.util.concurrent.CompletableFuture.encodeThrowable(CompletableFuture.java:332)\nCaused by: java.lang.OutOfMemoryError: Java heap space\n\tat java.base/java.util.Arrays.copyOf(Arrays.java:3541)\n\tat com.fasterxml.jackson.core.util.ByteArrayBuilder.toByteArray(ByteArrayBuilder.java:166)",
     "The Kafka listener failure is rooted in the JVM heap being exhausted while serialising the batch.", 0.95),
    (ML, MEM, "Traceback (most recent call last):\n  File \"/app/features/build.py\", line 212, in build_matrix\n    X = np.zeros((n_users, n_items), dtype=np.float64)\nnumpy.core._exceptions._ArrayMemoryError: Unable to allocate 18.6 GiB for an array with shape (2500000, 1000) and data type float64\n\nDuring handling of the above exception, another exception occurred:\n\nTraceback (most recent call last):\n  File \"/app/features/build.py\", line 219, in build_matrix\n    notify_failure(job_id)\n  File \"/app/features/notify.py\", line 31, in notify_failure\n    requests.post(WEBHOOK, json=payload, timeout=3)\nrequests.exceptions.ReadTimeout: HTTPSConnectionPool(host='hooks.example.com', port=443): Read timed out. (read timeout=3)",
     "The job's real failure is an 18.6 GiB allocation that exceeded memory; the read timeout is only in the failure notifier.", 0.90),
]

LEAKS = {
    "ip": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    "account_id": re.compile(r"(?<!\d)\d{12}(?!\d)"),
    "access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "resource_id": re.compile(r"\b(?:sg|subnet|vpc|vpce|ami|snap|vol|eni|igw|rtb|nat|i|db)-[0-9a-f]{8,17}\b"),
}


def tokens(text):
    t = re.sub(r"\d+", "#", text.lower())
    return set(re.findall(r"[a-z_#<>]{3,}", t))


def main():
    assert len(GOLD) == 50
    want = Counter({(t, c): n for c in CATEGORIES for t, n in ((BT, 4), (IC, 3), (ML, 3))})
    assert Counter((t, c) for t, c, *_ in GOLD) == want, "composition must be 4/3/3 per category"
    users = [g[2] for g in GOLD]
    assert len(set(users)) == 50, "duplicate gold prompts"
    for t, c, log, reason, conf in GOLD:
        for name, pat in LEAKS.items():
            assert not pat.search(log), f"{name} leak in gold log: {log[:80]}"
        assert 0.0 < conf < 1.0 and reason.endswith(".")

    with open(OUT, "w", encoding="utf-8") as f, open(META, "w", encoding="utf-8") as m:
        for i, (t, c, log, reason, conf) in enumerate(GOLD):
            answer = json.dumps({"category": c, "reason": reason, "confidence": conf}, ensure_ascii=False)
            f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": log},
                                             {"role": "assistant", "content": answer}]}, ensure_ascii=False) + "\n")
            m.write(json.dumps({"line": i + 1, "trap_type": t, "category": c}) + "\n")

    # ------------------------------------------------ validation (re-read from disk)
    lines = OUT.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
    gold, cats = [], Counter()
    for i, line in enumerate(lines, 1):
        obj = json.loads(line)
        msgs = obj["messages"]
        assert list(obj) == ["messages"] and [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == SYSTEM
        ans = json.loads(msgs[2]["content"])
        assert set(ans) == KEYS and ans["category"] in CATEGORIES and isinstance(ans["confidence"], float), i
        cats[ans["category"]] += 1
        gold.append(msgs[1]["content"])
    assert all(cats[c] == 10 for c in CATEGORIES)
    split_users = {}
    for p in SPLITS:
        for line in p.read_text(encoding="utf-8").splitlines():
            split_users[json.loads(line)["messages"][1]["content"]] = p.stem
    exact = [u for u in gold if u in split_users]
    assert not exact, f"{len(exact)} gold prompts also appear in train/valid/test"

    # near-duplicate report (exact-match is a weak leakage test; this catches template-level overlap)
    split_tok = [(tokens(u), s) for u, s in split_users.items()]
    near = []
    for i, u in enumerate(gold):
        g = tokens(u)
        best, src = max(((len(g & t) / len(g | t), s) for t, s in split_tok if g | t), key=lambda x: x[0])
        near.append((best, src, i))

    # ------------------------------------------------ summary
    print("All checks passed: 50 valid JSONL lines (10 per category), assistant JSON has exact keys, "
          "0 user prompts overlap with train/valid/test.\n")
    meta = [(t, c) for t, c, *_ in GOLD]
    print(f"{'category':<30} {BT:>14} {IC:>14} {'Multi-line':>11} {'total':>6}")
    print("-" * 79)
    for c in CATEGORIES:
        n = Counter(t for t, cc in meta if cc == c)
        print(f"{c:<30} {n[BT]:>14} {n[IC]:>14} {n[ML]:>11} {sum(n.values()):>6}")
    print("-" * 79)
    print(f"{'TOTAL':<30} {20:>14} {15:>14} {15:>11} {50:>6}")
    sims = sorted(near, reverse=True)
    print(f"\nNear-duplicate check (token Jaccard vs nearest train/valid/test prompt): "
          f"max={sims[0][0]:.2f}, median={sims[25][0]:.2f}, >=0.60: {sum(s >= 0.60 for s, *_ in sims)}")
    for s, src, i in sims[:3]:
        print(f"   {s:.2f} [{src}] gold #{i + 1}: {gold[i][:90]}")
    for trap in (BT, IC, ML):
        i = next(k for k, (t, *_r) in enumerate(GOLD) if t == trap)
        print(f"\nSample - {trap} (line {i + 1}):")
        print(json.dumps(json.loads(lines[i]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
