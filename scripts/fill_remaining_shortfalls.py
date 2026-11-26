#!/usr/bin/env python3
"""Fill Bins 2-5 of curated_bins/ to TARGET rows with SYNTHETIC, template-generated log lines.

IMPORTANT - provenance: every row this script appends is synthetic (hand-designed templates with
deterministic random slot values), unlike the rest of curated_bins/ which is extracted from real
logs. Each appended row is recorded in curated_bins/provenance/synthetic_rows.csv so synthetic rows
can be excluded from evaluation splits or dropped later. No marker is put inside log_text on purpose:
synthetic rows exist only in Bins 2-5, so a marker would leak the label.

Existing rows are never modified. Deterministic (string-seeded RNG) and idempotent (rows whose
log_text already exists are skipped; bins already at TARGET are left alone).
"""
import csv
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINS = ROOT / "curated_bins"
PROVENANCE = BINS / "provenance" / "synthetic_rows.csv"
FIELDS = ["log_text", "category", "reason", "confidence", "source_template"]
TARGET = 300
CAP = 5
EXPLICIT, INDIRECT = (0.90, 0.98), (0.78, 0.89)

# ---------------------------------------------------------------- slot vocabulary
APP = ["checkout-api", "payments-svc", "orders-svc", "inventory-svc", "user-profile", "catalog-api",
       "cart-svc", "shipping-svc", "notification-worker", "search-api", "billing-svc", "auth-gateway",
       "recommendation-svc", "ledger-svc", "reporting-worker", "pricing-engine", "fulfillment-svc"]
DBS = ["orders", "payments", "inventory", "users", "ledger", "catalog", "sessions", "billing"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-southeast-1", "ap-northeast-1"]
GREGIONS = ["us-central1", "us-east4", "europe-west1", "asia-southeast1"]
NAMESPACES = ["prod", "payments", "storefront", "platform", "checkout", "core"]
PROCS = ["java", "node", "python3", "gunicorn", "envoy", "ruby", "dotnet", "php-fpm"]
PATHS = ["v1/orders", "v1/checkout", "v2/cart/items", "v1/payments/authorize", "v1/users/me",
         "v1/search", "v2/inventory/reserve", "v1/shipping/quote", "v1/recommendations"]
EXT = ["api.stripe.com", "sqs.us-east-1.amazonaws.com", "hooks.slack.com", "oauth2.googleapis.com",
       "api.sendgrid.com", "sts.amazonaws.com"]
GRPC = [("orders.v1", "OrderService", "Order"), ("inventory.v1", "InventoryService", "Stock"),
        ("payments.v1", "PaymentService", "Charge"), ("users.v1", "ProfileService", "Profile"),
        ("pricing.v1", "PricingService", "Quote")]
APP_PORTS = [8080, 8443, 9090, 50051, 3000, 5000, 8000, 7070]       # never DB ports
DIRECTIVES = ["proxy_pas", "listn", "server_nmae", "proxy_read_timeot", "client_max_body", "upstrem"]
ENVS = ["DATABASE_URL", "REDIS_URL", "STRIPE_API_KEY", "JWT_SIGNING_KEY", "KAFKA_BROKERS",
        "OTEL_EXPORTER_OTLP_ENDPOINT", "S3_BUCKET_NAME", "SENTRY_DSN"]
PROPS = ["spring.datasource.url", "app.payments.api-key", "app.cache.ttl", "spring.kafka.bootstrap-servers",
         "app.feature-flags.endpoint"]
HELM_FIELDS = ["replicaCount", "resources.limits.memory", "service.port", "autoscaling.maxReplicas",
               "ingress.tls[0].secretName"]
BAD_FIELDS = ["livenessProbes", "resource", "envFrom.configMap", "imagePullPolicyy", "portss"]
CM_KEYS = ["LOG_LEVEL", "FEATURE_FLAGS_URL", "UPSTREAM_TIMEOUT_MS", "CACHE_TTL_SECONDS", "API_BASE_URL"]
PHP_FILES = ["Controller/ReportController", "Service/ExportService", "Repository/OrderRepository"]
FUNCS = ["load_features", "build_embeddings", "aggregate_daily_report", "parse_upload"]


def make_ctx(rng):
    mem_mi = rng.choice([256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096])
    limit_kb = mem_mi * 1024
    lim_gb = rng.choice([2, 4, 6, 8, 12, 16])
    heap = rng.choice([512, 1024, 2048, 4096, 8192])
    pool = rng.choice([5, 10, 16, 20, 25, 32, 40, 50, 64, 100])
    gpu_total = rng.choice([15.78, 22.17, 39.39, 79.15])
    lmem = rng.choice([128, 256, 512, 1024, 1536, 3008])
    max_b = rng.choice([1, 2, 4, 8]) * 1073741824
    pkg, svcname, thing = rng.choice(GRPC)
    ms = rng.choice([1000, 2000, 3000, 5000, 10000, 15000, 30000])
    return dict(
        svc=rng.choice(APP), db=rng.choice(DBS), region=rng.choice(REGIONS), gregion=rng.choice(GREGIONS),
        ns=rng.choice(NAMESPACES), proc=rng.choice(PROCS), path=rng.choice(PATHS), ext=rng.choice(EXT),
        port=rng.choice(APP_PORTS), eport=rng.randint(32768, 60999), pool=pool,
        waiting=rng.randint(4, 480), overflow=rng.choice([0, 5, 10, 20]), ms=ms, secf=f"{ms / 1000 - 0.0001 * rng.randint(1, 9):.4f}",
        s=rng.choice([5, 10, 15, 30, 60]), s_small=rng.choice([1, 2, 3, 5]),
        maxconn=rng.choice([100, 150, 200, 500, 1000, 5000]), pct=rng.randint(85, 100), n=rng.randint(2, 9999),
        mem_mi=mem_mi, usage_mi=mem_mi - rng.randint(0, 3), limit_kb=limit_kb, usage_kb=limit_kb,
        rss_kb=limit_kb - rng.randint(300, 9000), vm_kb=limit_kb * rng.randint(2, 6) + rng.randint(1000, 90000),
        frss_kb=rng.randint(1000, 40000), uid=rng.choice([0, 1000, 1001, 65532]), pgt=rng.randint(400, 9000),
        adj=rng.choice([-997, 968, 984, 999, 1000]), failcnt=rng.randint(10, 90000),
        lmem=lmem, dur=f"{rng.uniform(900, 29000):.2f}", bdur=rng.randint(900, 29000),
        avail=rng.randint(20000, 99000), usage_ki=limit_kb + rng.randint(1, 900000), req_mi=rng.choice([128, 256, 512]),
        xmx=heap, heap=heap, meta=rng.choice([128, 256, 384, 512]), dmem=rng.choice([64, 128, 256, 512, 1024]),
        before=int(heap * rng.uniform(0.96, 0.999)), after=int(heap * rng.uniform(0.93, 0.99)),
        pause=rng.randint(180, 9000), chunk=rng.choice([16777216, 4194304, 8388608, 2097152]),
        used_b=max_b - rng.choice([16777216, 4194304, 8388608]), max_b=max_b,
        dump_b=heap * 1048576 - rng.randint(1000000, 90000000), dumps=f"{rng.uniform(2, 60):.3f}",
        used_gb=f"{lim_gb + rng.uniform(0.05, 1.5):.1f}", lim_gb=lim_gb,
        gb2=f"{heap / 1024 * 0.95:.1f}", gb1=f"{heap / 1024 * rng.uniform(0.96, 1.2):.1f}",
        old=rng.choice([512, 1024, 2048, 4096]), mc_a=f"{heap * 0.98:.1f}", mc_c=f"{heap * 0.97:.1f}",
        mu=rng.randint(10, 300), gib=f"{rng.uniform(1.5, 120):.2f}", rows=rng.randint(100000, 9000000),
        cols=rng.choice([128, 256, 512, 768, 1024, 4096]), func=rng.choice(FUNCS),
        rss_mb=mem_mi + rng.randint(1, 400), lim_mb=mem_mi, try_mib=rng.choice([20, 64, 256, 512, 1024, 2048]),
        gpu_gib=gpu_total, alloc_gib=f"{gpu_total * rng.uniform(0.9, 0.98):.2f}", free_mib=rng.randint(3, 180),
        req_mb=rng.choice([64, 128, 256, 512]), heap_mb=heap, um=rng.choice([1024, 2048, 6144, 13312]),
        sz=rng.choice([8192, 16384, 1048576, 268435456]), mbytes=rng.choice([134217728, 268435456, 1073741824]),
        php_b=rng.choice([134217728, 268435456, 536870912]), try_b=rng.choice([4096, 20480, 2097152, 8388608]),
        phpfile=rng.choice(PHP_FILES), line=rng.randint(12, 980), max_gib=f"{rng.choice([4, 8, 9.31, 18.63]):.2f}",
        mbl=rng.choice([5, 10, 20, 50]), grpc_pkg=pkg, grpc_svc=svcname, thing=thing,
        container=rng.choice(["app", "server", "worker", "api", "main"]),
        key=rng.choice(CM_KEYS), directive=rng.choice(DIRECTIVES), field=rng.choice(HELM_FIELDS),
        badfield=rng.choice(BAD_FIELDS), env=rng.choice(ENVS), prop=rng.choice(PROPS),
        retries=rng.choice([10, 20, 50]),
    )


def T(slug, source, level, explicit, msg, reason, svc="{svc}"):
    return dict(slug=slug, source=source, level=level, explicit=explicit, msg=msg, reason=reason, svc=svc)


# ---------------------------------------------------------------- Bin 2: database connection failure
BIN2 = [
    T("rds_postgres_reserved_connection_slots", "aws/rds-postgres", "FATAL", True,
      "FATAL: remaining connection slots are reserved for non-replication superuser connections (db={db})",
      "{svc} could not open a new session because the RDS PostgreSQL instance hit max_connections."),
    T("psycopg2_too_many_clients", "python/psycopg2", "ERROR", True,
      "psycopg2.OperationalError: connection to server at \"{db}-db.<RESOURCE_ID>.{region}.rds.amazonaws.com\" (<IP>), port 5432 failed: FATAL: sorry, too many clients already",
      "{svc} was refused by PostgreSQL because the server had no free client connection slots."),
    T("pymysql_too_many_connections_1040", "python/pymysql", "ERROR", True,
      "pymysql.err.OperationalError: (1040, 'Too many connections') host={db}-mysql.<RESOURCE_ID>.{region}.rds.amazonaws.com",
      "{svc} could not connect because the RDS MySQL instance exceeded its max_connections limit."),
    T("aurora_failover_connection_reset_jdbc", "aws/aurora-postgres", "ERROR", True,
      "org.postgresql.util.PSQLException: An I/O error occurred while sending to the backend. Caused by: java.net.SocketException: Connection reset (host={db}-cluster.cluster-<RESOURCE_ID>.{region}.rds.amazonaws.com:5432)",
      "{svc}'s JDBC connection to the Aurora writer was reset during a cluster failover."),
    T("rds_event_multi_az_failover", "aws/rds-events", "WARN", False,
      "RDS-EVENT-0049: Multi-AZ instance failover completed for DB instance {db}-prod (<RESOURCE_ID>); existing client connections were dropped",
      "A Multi-AZ failover of the {db} RDS instance dropped every open client connection.", svc="{db}-db"),
    T("aurora_stale_writer_readonly_transaction", "aws/aurora-postgres", "ERROR", False,
      "ERROR: cannot execute UPDATE in a read-only transaction (session pinned to former writer {db}-instance-1 after failover)",
      "{svc} kept using a cached connection to the demoted Aurora writer after failover, so writes failed."),
    T("mysql_server_has_gone_away_2006", "python/sqlalchemy", "ERROR", True,
      "sqlalchemy.exc.OperationalError: (MySQLdb.OperationalError) (2006, 'MySQL server has gone away')",
      "{svc}'s pooled MySQL connection was closed by the server, so the next query failed."),
    T("mysql_lost_connection_during_query_2013", "python/pymysql", "ERROR", True,
      "pymysql.err.OperationalError: (2013, 'Lost connection to MySQL server during query') host={db}-mysql.<RESOURCE_ID>.{region}.rds.amazonaws.com:3306",
      "{svc} lost its MySQL connection mid-query, typically from a server restart or network drop."),
    T("mysql_cant_connect_2003_timeout", "python/mysqlclient", "ERROR", True,
      "MySQLdb.OperationalError: (2003, \"Can't connect to MySQL server on '<IP>:3306' (110)\")",
      "{svc} timed out opening a TCP connection to the MySQL server on port 3306."),
    T("pgbouncer_max_client_conn", "pgbouncer", "WARN", True,
      "C-<RESOURCE_ID>: {db}/app_rw@<IP>:{eport} closing because: no more connections allowed (max_client_conn) (age=0s)",
      "PgBouncer rejected a new client for {db} because max_client_conn was already reached.", svc="pgbouncer-{db}"),
    T("pgbouncer_query_wait_timeout", "pgbouncer", "WARN", True,
      "C-<RESOURCE_ID>: {db}/app_rw@<IP>:{eport} closing because: query_wait_timeout (age={s}s)",
      "PgBouncer closed a waiting client because no pooled server connection to {db} freed up in time.", svc="pgbouncer-{db}"),
    T("pgbouncer_server_login_retry", "pgbouncer", "ERROR", True,
      "S-<RESOURCE_ID>: {db}/app_rw@<IP>:5432 closing because: server login has been failing, try again later (server_login_retry)",
      "PgBouncer could not log in to the upstream PostgreSQL server for {db} and paused new server connections.", svc="pgbouncer-{db}"),
    T("pgbouncer_pool_full_client_error", "python/psycopg2", "ERROR", True,
      "psycopg2.OperationalError: ERROR: no more connections allowed (max_client_conn) via pgbouncer-{db}:6432",
      "{svc} was turned away by PgBouncer because its client connection limit was exhausted."),
    T("cloudsql_proxy_dial_connection_refused", "gcp/cloudsql-proxy", "ERROR", True,
      "[<RESOURCE_ID>:{gregion}:{db}-pg] failed to connect to instance: Dial error: failed to dial (connection name = \"<RESOURCE_ID>:{gregion}:{db}-pg\"): dial tcp <IP>:3307: connect: connection refused",
      "The Cloud SQL Auth Proxy sidecar for {svc} could not reach the Cloud SQL instance (connection refused).", svc="{svc}-cloudsql-proxy"),
    T("cloudsql_proxy_local_connection_reset", "gcp/cloudsql-proxy", "ERROR", True,
      "Reading data from local connection on <IP>:5432 had error: read tcp <IP>:5432-><IP>:{eport}: read: connection reset by peer",
      "The Cloud SQL Proxy connection used by {svc} was reset mid-session.", svc="{svc}-cloudsql-proxy"),
    T("cloudsql_proxy_ephemeral_cert_refresh_failed", "gcp/cloudsql-proxy", "WARN", False,
      "[<RESOURCE_ID>:{gregion}:{db}-pg] refresh failed: ephemeral certificate for instance expired; new connections will fail until refresh succeeds",
      "The Cloud SQL Proxy for {svc} could not refresh its ephemeral client certificate, so new DB connections were blocked.", svc="{svc}-cloudsql-proxy"),
    T("cloudsql_unix_socket_connection_refused", "python/psycopg2", "ERROR", True,
      "psycopg2.OperationalError: connection to server on socket \"/cloudsql/<RESOURCE_ID>:{gregion}:{db}-pg/.s.PGSQL.5432\" failed: Connection refused",
      "{svc} could not connect to Cloud SQL because the proxy's unix socket was not accepting connections."),
    T("pymongo_server_selection_timeout_rs", "mongodb/pymongo", "ERROR", True,
      "pymongo.errors.ServerSelectionTimeoutError: {db}-rs0-1.{db}-rs.{ns}.svc.cluster.local:27017: timed out, Timeout: {s}s, Topology Description: <TopologyDescription id: <UUID>, topology_type: ReplicaSetNoPrimary>",
      "{svc} found no reachable MongoDB replica-set member within the server selection timeout."),
    T("pymongo_no_primary_selector", "mongodb/pymongo", "ERROR", True,
      "pymongo.errors.ServerSelectionTimeoutError: No replica set members match selector \"Primary()\", Timeout: {s}.0s",
      "{svc} could not write because the MongoDB replica set had no elected primary."),
    T("node_mongo_network_error_closed", "mongodb/node-driver", "ERROR", True,
      "MongoNetworkError: connection {n} to <IP>:27017 closed",
      "{svc}'s MongoDB driver connection was closed by the server or network."),
    T("node_mongo_network_timeout", "mongodb/node-driver", "ERROR", True,
      "MongoNetworkTimeoutError: connection {n} to <IP>:27017 timed out",
      "{svc} timed out on an open MongoDB connection."),
    T("node_mongo_server_selection_enotfound", "mongodb/node-driver", "ERROR", True,
      "MongoServerSelectionError: getaddrinfo ENOTFOUND {db}-rs0-2.{db}-rs.{ns}.svc.cluster.local",
      "{svc} could not resolve a MongoDB replica-set member hostname, so no server could be selected."),
    T("java_mongo_timeout_writable_server", "mongodb/java-driver", "ERROR", True,
      "com.mongodb.MongoTimeoutException: Timed out after {ms} ms while waiting for a server that matches WritableServerSelector. Client view of cluster state is {{type=REPLICA_SET, servers=[{{address=<IP>:27017, type=UNKNOWN, state=CONNECTING}}]}}",
      "{svc} timed out waiting for a writable MongoDB primary."),
    T("java_mongo_socket_open_refused", "mongodb/java-driver", "ERROR", True,
      "com.mongodb.MongoSocketOpenException: Exception opening socket; nested exception is java.net.ConnectException: Connection refused to <IP>:27017",
      "{svc} could not open a socket to MongoDB because the connection was refused."),
    T("java_mongo_wait_queue_full", "mongodb/java-driver", "ERROR", True,
      "com.mongodb.MongoWaitQueueFullException: Too many threads are already waiting for a connection. Max number of threads (maxWaitQueueSize) of {waiting} has been exceeded.",
      "{svc} exhausted its MongoDB connection pool and the wait queue overflowed."),
    T("node_mongo_pool_cleared", "mongodb/node-driver", "WARN", False,
      "MongoPoolClearedError: Connection pool for <IP>:27017 was cleared because another operation failed with: \"connection {n} to <IP>:27017 timed out\"",
      "{svc}'s MongoDB pool was cleared after a sibling connection timed out, failing in-flight operations."),
    T("elasticache_readonly_replica_after_failover", "aws/elasticache-redis", "ERROR", True,
      "redis.exceptions.ReadOnlyError: You can't write against a read only replica. (endpoint {db}-cache.<RESOURCE_ID>.ng.0001.cache.amazonaws.com:6379)",
      "{svc} kept writing to a node that ElastiCache had demoted to replica during failover."),
    T("redis_py_connection_reset_6379", "redis/redis-py", "ERROR", True,
      "redis.exceptions.ConnectionError: Error while reading from {db}-cache.<RESOURCE_ID>.cache.amazonaws.com:6379 : (104, 'Connection reset by peer')",
      "{svc}'s Redis connection on port 6379 was reset by the server."),
    T("redis_py_socket_timeout_6379", "redis/redis-py", "ERROR", True,
      "redis.exceptions.TimeoutError: Timeout reading from {db}-cache.<RESOURCE_ID>.cache.amazonaws.com:6379 (socket_timeout={s_small}.0)",
      "{svc} timed out reading a Redis reply on port 6379."),
    T("redis_py_connection_refused_111", "redis/redis-py", "ERROR", True,
      "redis.exceptions.ConnectionError: Error 111 connecting to <IP>:6379. Connection refused.",
      "{svc} could not connect to Redis because nothing was accepting connections on port 6379."),
    T("ioredis_econnreset", "redis/ioredis", "ERROR", True,
      "[ioredis] Unhandled error event: Error: read ECONNRESET at TCP.onStreamRead (node:internal/stream_base_commons:217:20) (redis <IP>:6379)",
      "{svc}'s ioredis client lost its Redis connection with ECONNRESET."),
    T("ioredis_max_retries_per_request", "redis/ioredis", "ERROR", False,
      "MaxRetriesPerRequestError: Reached the max retries per request limit (which is {retries}). Refer to \"maxRetriesPerRequest\" option for details. (redis <IP>:6379)",
      "{svc} gave up on Redis commands after repeated reconnect attempts failed."),
    T("lettuce_command_timeout", "redis/lettuce", "ERROR", True,
      "io.lettuce.core.RedisCommandTimeoutException: Command timed out after {ms} millisecond(s) (redis://{db}-cache.{ns}.svc.cluster.local:6379)",
      "{svc}'s Lettuce client timed out waiting for Redis to answer."),
    T("lettuce_unable_to_connect", "redis/lettuce", "ERROR", True,
      "io.lettuce.core.RedisConnectionException: Unable to connect to {db}-cache.<RESOURCE_ID>.cache.amazonaws.com/<IP>:6379",
      "{svc} could not establish a Lettuce connection to its ElastiCache Redis endpoint."),
    T("jedis_pool_exhausted", "redis/jedis", "ERROR", True,
      "redis.clients.jedis.exceptions.JedisExhaustedPoolException: Could not get a resource since the pool is exhausted (maxTotal={pool})",
      "{svc} exhausted its Jedis connection pool to Redis."),
    T("hikari_connection_not_available_timeout", "jdbc/hikaricp", "ERROR", True,
      "java.sql.SQLTransientConnectionException: HikariPool-1 - Connection is not available, request timed out after {ms}ms (total={pool}, active={pool}, idle=0, waiting={waiting})",
      "{svc} could not borrow a JDBC connection because every HikariCP connection was in use."),
    T("hikari_pool_init_communications_link", "jdbc/hikaricp", "ERROR", True,
      "com.zaxxer.hikari.pool.HikariPool$PoolInitializationException: Failed to initialize pool: Communications link failure. The last packet sent successfully to the server was 0 milliseconds ago.",
      "{svc} could not start because HikariCP failed to open its initial connections to MySQL."),
    T("hikari_connection_leak_detected", "jdbc/hikaricp", "WARN", False,
      "HikariPool-1 - Connection leak detection triggered for org.postgresql.jdbc.PgConnection@<UUID> on thread http-nio-8080-exec-{n}, stack trace follows",
      "{svc} held a pooled connection past the leak threshold, starving the HikariCP pool."),
    T("hikari_failed_validate_connection", "jdbc/hikaricp", "WARN", False,
      "HikariPool-1 - Failed to validate connection org.postgresql.jdbc.PgConnection@<UUID> (This connection has been closed.). Possibly consider using a shorter maxLifetime value.",
      "{svc}'s pool handed out connections already closed by the database side."),
    T("sqlalchemy_queuepool_limit_timeout", "python/sqlalchemy", "ERROR", True,
      "sqlalchemy.exc.TimeoutError: QueuePool limit of size {pool} overflow {overflow} reached, connection timed out, timeout {s}.00",
      "{svc} waited too long for a SQLAlchemy pooled connection because the pool was saturated."),
    T("sqlalchemy_server_closed_unexpectedly", "python/sqlalchemy", "ERROR", True,
      "sqlalchemy.exc.OperationalError: (psycopg2.OperationalError) server closed the connection unexpectedly. This probably means the server terminated abnormally before or while processing the request.",
      "{svc}'s PostgreSQL backend connection was terminated unexpectedly."),
    T("node_pg_pool_connect_timeout", "node/pg", "ERROR", True,
      "Error: timeout exceeded when trying to connect at Timeout._onTimeout (/app/node_modules/pg-pool/index.js:45:11) (pool max={pool}, waitingCount={waiting})",
      "{svc}'s node-postgres pool could not hand out a connection before the connect timeout."),
    T("node_pg_connection_terminated", "node/pg", "ERROR", True,
      "Error: Connection terminated unexpectedly at Connection.<anonymous> (/app/node_modules/pg/lib/client.js:132:73)",
      "{svc}'s node-postgres connection was terminated by the server or network."),
    T("node_pg_econnrefused_5432", "node/pg", "ERROR", True,
      "Error: connect ECONNREFUSED <IP>:5432 at TCPConnectWrap.afterConnect [as oncomplete] (node:net:1555:16)",
      "{svc} could not reach PostgreSQL on port 5432 (connection refused)."),
    T("pgxpool_acquire_deadline", "go/pgx", "ERROR", True,
      "failed to acquire connection from pool: context deadline exceeded (pgxpool max_conns={pool})",
      "{svc} could not acquire a pgx pool connection before its context deadline."),
    T("pgx_dial_connection_timed_out", "go/pgx", "ERROR", True,
      "failed to connect to `host={db}-db.<RESOURCE_ID>.{region}.rds.amazonaws.com user=app database={db}`: dial error (dial tcp <IP>:5432: connect: connection timed out)",
      "{svc} timed out dialing its RDS PostgreSQL endpoint."),
    T("rds_pg_hba_no_encryption", "aws/rds-postgres", "FATAL", True,
      "FATAL: no pg_hba.conf entry for host \"<IP>\", user \"app_rw\", database \"{db}\", no encryption",
      "{svc} tried a non-TLS connection to an RDS PostgreSQL instance that requires SSL (rds.force_ssl=1)."),
    T("jdbc_ssl_pkix_path_building", "jdbc/postgresql", "ERROR", True,
      "org.postgresql.util.PSQLException: SSL error: PKIX path building failed: unable to find valid certification path to requested target (rds-ca-rsa2048-g1)",
      "{svc} failed the TLS handshake with RDS because the RDS CA bundle is missing from its truststore."),
    T("mysql_jdbc_ssl_handshake_protocol", "jdbc/mysql-connector", "ERROR", True,
      "java.sql.SQLNonTransientConnectionException: Could not create connection to database server. Caused by: javax.net.ssl.SSLHandshakeException: No appropriate protocol (protocol is disabled or cipher suites are inappropriate)",
      "{svc} could not negotiate a TLS protocol with MySQL, so the DB connection failed."),
    T("psycopg2_ssl_syscall_eof", "python/psycopg2", "ERROR", False,
      "psycopg2.OperationalError: SSL SYSCALL error: EOF detected (host={db}-db.<RESOURCE_ID>.{region}.rds.amazonaws.com)",
      "{svc}'s TLS session to PostgreSQL ended abruptly, usually from a dropped or idle-killed connection."),
    T("go_sql_driver_bad_connection", "go/database-sql", "WARN", False,
      "[mysql] driver: bad connection to {db}-mysql.<RESOURCE_ID>.{region}.rds.amazonaws.com:3306; retrying query",
      "{svc} reused a MySQL connection the server had already closed."),
    T("rds_proxy_borrow_timeout", "aws/rds-proxy", "ERROR", True,
      "Timed out waiting to borrow a connection from the pool for target group default of proxy {db}-proxy (<RESOURCE_ID>), MaxConnectionsPercent={pct}",
      "{svc} could not borrow a connection from RDS Proxy because the target pool was saturated."),
    T("rds_mysql_aborted_connection_timeout", "aws/rds-mysql", "WARN", False,
      "[Warning] Aborted connection {n} to db: '{db}' user: 'app_rw' host: '<IP>' (Got timeout reading communication packets)",
      "The {db} MySQL server aborted a client connection after the client stopped responding.", svc="{db}-mysql"),
]

# ---------------------------------------------------------------- Bin 3: memory exhaustion
BIN3 = [
    T("kubelet_container_oomkilled_137", "k8s/kubelet", "ERROR", True,
      "Container {container} in pod {svc}-<POD_ID> was OOMKilled: exitCode=137, memory limit {mem_mi}Mi, working set {usage_mi}Mi (cgroup memory.max reached)",
      "{svc}'s container exceeded its {mem_mi}Mi cgroup memory limit and was OOMKilled."),
    T("k8s_backoff_last_state_oomkilled", "k8s/events", "WARN", True,
      "Back-off restarting failed container {container} in pod {svc}-<POD_ID> (lastState.terminated.reason=OOMKilled, exitCode=137, restartCount={n})",
      "{svc} is crash-looping because its container keeps being OOMKilled."),
    T("kernel_memcg_oom_killed_process", "linux/kernel", "ERROR", True,
      "Memory cgroup out of memory: Killed process <PID> ({proc}) total-vm:{vm_kb}kB, anon-rss:{rss_kb}kB, file-rss:{frss_kb}kB, shmem-rss:0kB, UID:{uid} pgtables:{pgt}kB oom_score_adj:{adj}",
      "The kernel killed {proc} in {svc}'s pod because its memory cgroup ran out of memory."),
    T("kernel_oom_kill_constraint_memcg", "linux/kernel", "ERROR", True,
      "oom-kill:constraint=CONSTRAINT_MEMCG,nodemask=(null),cpuset=cri-containerd-<UUID>.scope,mems_allowed=0,oom_memcg=/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod<UUID>.slice,task={proc},pid=<PID>,uid={uid}",
      "The kernel OOM killer fired inside {svc}'s pod cgroup because it hit its memory limit."),
    T("kernel_memcg_usage_at_limit", "linux/kernel", "WARN", False,
      "memory: usage {usage_kb}kB, limit {limit_kb}kB, failcnt {failcnt}",
      "{svc}'s cgroup memory usage reached its limit and allocations started failing."),
    T("containerd_task_oom_event", "containerd", "ERROR", True,
      "TaskOOM event container_id=<UUID> pod={svc}-<POD_ID> namespace={ns}",
      "containerd reported an OOM event for {svc}'s container."),
    T("ecs_container_killed_memory", "aws/ecs", "ERROR", True,
      "Essential container in task exited: OutOfMemoryError: Container killed due to memory usage (task <UUID>, container {container}, hard limit {mem_mi} MiB)",
      "ECS killed {svc}'s container because it exceeded its {mem_mi} MiB hard memory limit."),
    T("lambda_runtime_out_of_memory", "aws/lambda", "ERROR", True,
      "REPORT RequestId: <UUID> Duration: {dur} ms Billed Duration: {bdur} ms Memory Size: {lmem} MB Max Memory Used: {lmem} MB Error Type: Runtime.OutOfMemory",
      "The {svc} Lambda function used all {lmem} MB of configured memory and was terminated."),
    T("kubelet_evicted_node_low_memory", "k8s/kubelet", "WARN", True,
      "Evicted pod {svc}-<POD_ID>: The node was low on resource: memory. Threshold quantity: 100Mi, available: {avail}Ki. Container {container} was using {usage_ki}Ki, request is {req_mi}Mi.",
      "The kubelet evicted {svc} under node memory pressure because it used far more than its memory request."),
    T("k8s_node_has_insufficient_memory", "k8s/node-controller", "WARN", False,
      "Node ip-<IP>.{region}.compute.internal status is now: NodeHasInsufficientMemory",
      "The node hosting {svc} ran low on allocatable memory, putting its pods at risk of eviction."),
    T("jvm_oom_java_heap_space", "jvm/spring-boot", "ERROR", True,
      "java.lang.OutOfMemoryError: Java heap space (max heap -Xmx{xmx}m) at java.base/java.util.Arrays.copyOf(Arrays.java:3537)",
      "{svc} exhausted its {xmx} MB JVM heap."),
    T("jvm_oom_gc_overhead_limit", "jvm/spring-boot", "ERROR", True,
      "Exception in thread \"http-nio-8080-exec-{n}\" java.lang.OutOfMemoryError: GC overhead limit exceeded",
      "{svc}'s JVM spent almost all its time in GC while recovering almost no heap."),
    T("jvm_oom_metaspace", "jvm/spring-boot", "ERROR", True,
      "java.lang.OutOfMemoryError: Metaspace (MaxMetaspaceSize={meta}m) while defining class com.example.generated.Proxy${n}",
      "{svc} filled its {meta} MB Metaspace, typically from runaway dynamic class generation."),
    T("jvm_oom_direct_buffer_memory", "jvm/netty", "ERROR", True,
      "java.lang.OutOfMemoryError: Direct buffer memory (MaxDirectMemorySize={dmem}m) at io.netty.buffer.PoolArena$DirectArena.allocateDirect(PoolArena.java:718)",
      "{svc} exhausted its {dmem} MB off-heap direct buffer budget."),
    T("jvm_oom_unable_create_native_thread", "jvm/spring-boot", "ERROR", True,
      "java.lang.OutOfMemoryError: unable to create native thread: possibly out of memory or process/resource limits reached",
      "{svc} could not create another thread because native memory or thread limits were exhausted."),
    T("jvm_oom_requested_array_size", "jvm/spring-boot", "ERROR", True,
      "java.lang.OutOfMemoryError: Requested array size exceeds VM limit (building export for {rows} rows)",
      "{svc} tried to allocate an array larger than the JVM allows while building a large in-memory export."),
    T("g1_full_gc_compaction_pause", "jvm/gc-log", "WARN", False,
      "[gc] GC({n}) Pause Full (G1 Compaction Pause) {before}M->{after}M({heap}M) {pause}.{s_small}ms",
      "{svc}'s G1 full GC reclaimed almost nothing, a sign the heap is nearly exhausted."),
    T("g1_to_space_exhausted", "jvm/gc-log", "WARN", False,
      "[gc] GC({n}) To-space exhausted; Pause Young (Normal) (G1 Evacuation Pause) {before}M->{after}M({heap}M) {pause}ms",
      "{svc}'s G1 collector ran out of to-space during evacuation because the heap is nearly full."),
    T("netty_out_of_direct_memory", "jvm/netty", "ERROR", True,
      "io.netty.util.internal.OutOfDirectMemoryError: failed to allocate {chunk} byte(s) of direct memory (used: {used_b}, max: {max_b})",
      "{svc}'s Netty allocator hit the direct-memory ceiling."),
    T("jvm_heap_dump_on_oom", "jvm/spring-boot", "WARN", False,
      "Dumping heap to /tmp/java_pid<PID>.hprof ... Heap dump file created [{dump_b} bytes in {dumps} secs]",
      "{svc}'s JVM wrote a heap dump, which happens when an OutOfMemoryError is thrown."),
    T("spark_executor_lost_yarn_memory", "spark/driver", "ERROR", True,
      "ExecutorLostFailure (executor {n} exited caused by one of the running tasks) Reason: Container killed by YARN for exceeding memory limits. {used_gb} GB of {lim_gb} GB physical memory used. Consider boosting spark.executor.memoryOverhead.",
      "A Spark executor for {svc} was killed by YARN for exceeding its {lim_gb} GB container memory."),
    T("yarn_running_beyond_physical_memory", "hadoop/yarn", "ERROR", True,
      "Container [pid=<PID>,containerID=container_<UUID>] is running beyond physical memory limits. Current usage: {used_gb} GB of {lim_gb} GB physical memory used. Killing container.",
      "YARN killed {svc}'s container for exceeding its {lim_gb} GB physical memory limit."),
    T("elasticsearch_parent_circuit_breaker", "elasticsearch", "ERROR", True,
      "CircuitBreakingException: [parent] Data too large, data for [<http_request>] would be [{gb1}gb], which is larger than the limit of [{gb2}gb]",
      "Elasticsearch rejected a request from {svc} because the parent memory circuit breaker tripped."),
    T("node_reached_heap_limit", "node/v8", "FATAL", True,
      "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory (--max-old-space-size={old})",
      "{svc}'s Node.js process hit its {old} MB V8 heap limit and aborted."),
    T("node_ineffective_mark_compacts", "node/v8", "FATAL", True,
      "FATAL ERROR: Ineffective mark-compacts near heap limit Allocation failed - JavaScript heap out of memory",
      "{svc}'s V8 garbage collector could not free enough heap, so Node.js aborted."),
    T("node_gc_trace_allocation_failure", "node/v8", "WARN", False,
      "[<PID>] Mark-Compact {mc_a} ({heap}.0) -> {mc_c} ({heap}.0) MB, {pause}.1 / 0.0 ms (average mu = 0.{mu}, current mu = 0.0{s_small}) allocation failure; scavenge might not succeed",
      "{svc}'s Node.js GC is thrashing near the heap limit."),
    T("node_array_buffer_allocation_failed", "node/runtime", "ERROR", True,
      "RangeError: Array buffer allocation failed at new ArrayBuffer (<anonymous>) at Buffer.allocUnsafe (node:buffer:384:3)",
      "{svc} could not allocate a large Buffer because process memory was exhausted."),
    T("node_worker_out_of_memory", "node/runtime", "ERROR", True,
      "Error [ERR_WORKER_OUT_OF_MEMORY]: Worker terminated due to reaching memory limit: JS heap out of memory",
      "A Node.js worker thread in {svc} hit its resourceLimits heap cap and was terminated."),
    T("python_numpy_unable_to_allocate", "python/numpy", "ERROR", True,
      "numpy.core._exceptions._ArrayMemoryError: Unable to allocate {gib} GiB for an array with shape ({rows}, {cols}) and data type float64",
      "{svc} tried to allocate a {gib} GiB NumPy array that did not fit in available memory."),
    T("python_memoryerror_in_function", "python/app", "ERROR", True,
      "MemoryError raised in {func}() while materialising {rows} records into a list",
      "{svc} ran out of memory loading a large batch fully into memory."),
    T("gunicorn_worker_sigkill_oom", "gunicorn", "ERROR", True,
      "[<PID>] [ERROR] Worker (pid:<PID>) was sent SIGKILL! Perhaps out of memory?",
      "A Gunicorn worker in {svc} was SIGKILLed, almost always by the OOM killer."),
    T("gunicorn_worker_rss_limit_restart", "gunicorn", "WARN", False,
      "[<PID>] [WARNING] Worker with pid <PID> exceeded max RSS {rss_mb}MB (limit {lim_mb}MB); restarting",
      "A Gunicorn worker in {svc} grew past its RSS limit and was recycled."),
    T("celery_worker_lost_sigkill", "celery", "ERROR", False,
      "billiard.exceptions.WorkerLostError: Worker exited prematurely: signal 9 (SIGKILL) Job: {n}.",
      "A Celery worker in {svc} was SIGKILLed mid-task, typically by the OOM killer."),
    T("uwsgi_reload_on_rss", "uwsgi", "WARN", False,
      "worker {s_small} (pid: <PID>) is taking too much memory: {rss_mb} MB > reload-on-rss {lim_mb} MB, recycling",
      "A uWSGI worker in {svc} exceeded its RSS threshold and was recycled."),
    T("pytorch_cuda_out_of_memory", "python/pytorch", "ERROR", True,
      "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate {try_mib}.00 MiB (GPU 0; {gpu_gib} GiB total capacity; {alloc_gib} GiB already allocated; {free_mib}.00 MiB free)",
      "{svc}'s model ran out of GPU memory on device 0."),
    T("go_runtime_out_of_memory", "go/runtime", "FATAL", True,
      "fatal error: runtime: out of memory (requested {req_mb}MB, heap in use {heap_mb}MB)",
      "{svc}'s Go runtime could not obtain more memory from the OS."),
    T("go_runtime_cannot_allocate", "go/runtime", "FATAL", True,
      "fatal error: runtime: cannot allocate memory (mmap of {mbytes} bytes failed: errno=12)",
      "{svc}'s Go runtime failed an mmap with ENOMEM."),
    T("go_gomemlimit_soft_limit_exceeded", "go/runtime", "WARN", False,
      "GC: soft memory limit GOMEMLIMIT={lim_mb}MiB exceeded; live heap {rss_mb}MiB, GC CPU fraction {pct}%",
      "{svc}'s Go heap exceeded GOMEMLIMIT and GC is consuming most of the CPU."),
    T("redis_oom_command_not_allowed", "redis/redis-py", "ERROR", True,
      "redis.exceptions.ResponseError: OOM command not allowed when used memory > 'maxmemory'.",
      "Redis rejected {svc}'s write because the server is at maxmemory with a noeviction policy."),
    T("elasticache_memory_usage_alarm", "aws/elasticache-redis", "WARN", False,
      "CloudWatch alarm {db}-cache-memory: DatabaseMemoryUsagePercentage {pct}% > 95% on node 0001 (maxmemory-policy=noeviction)",
      "The {db} ElastiCache node is almost out of memory and will start rejecting writes.", svc="{db}-cache"),
    T("redis_bgsave_fork_cannot_allocate", "redis/server", "ERROR", True,
      "Can't save in background: fork: Cannot allocate memory",
      "Redis could not fork for a background save because the host lacked memory.", svc="{db}-redis"),
    T("redis_maxmemory_evictions", "redis/server", "WARN", False,
      "maxmemory reached: evicted {n} keys in last 60s (maxmemory-policy allkeys-lru, used_memory={um}mb)",
      "Redis is evicting keys continuously because it is at its maxmemory limit.", svc="{db}-redis"),
    T("postgres_out_of_memory_executor_state", "aws/rds-postgres", "ERROR", True,
      "ERROR: out of memory DETAIL: Failed on request of size {sz} in memory context \"ExecutorState\".",
      "A query from {svc} exhausted PostgreSQL backend memory."),
    T("mysql_innodb_mmap_failed_enomem", "aws/rds-mysql", "ERROR", True,
      "[ERROR] [MY-012681] [InnoDB] mmap({mbytes} bytes) failed; errno 12 (Cannot allocate memory)",
      "The MySQL server could not map {mbytes} bytes for InnoDB because the instance was out of memory.", svc="{db}-mysql"),
    T("dotnet_out_of_memory_exception", "dotnet/runtime", "ERROR", True,
      "System.OutOfMemoryException: Insufficient memory to continue the execution of the program.",
      "{svc}'s .NET process ran out of managed memory."),
    T("ruby_no_memory_error", "ruby/puma", "ERROR", True,
      "NoMemoryError: failed to allocate memory (puma worker {s_small}, pid <PID>)",
      "A Puma worker in {svc} failed to allocate memory."),
    T("php_allowed_memory_size_exhausted", "php-fpm", "FATAL", True,
      "PHP Fatal error: Allowed memory size of {php_b} bytes exhausted (tried to allocate {try_b} bytes) in /var/www/app/src/{phpfile}.php on line {line}",
      "{svc}'s PHP script exceeded memory_limit."),
    T("clickhouse_memory_limit_exceeded", "clickhouse", "ERROR", True,
      "Code: 241. DB::Exception: Memory limit (for query) exceeded: would use {gib} GiB (attempt to allocate chunk of {chunk} bytes), maximum: {max_gib} GiB. (MEMORY_LIMIT_EXCEEDED)",
      "A ClickHouse query from {svc} exceeded the per-query memory limit."),
    T("envoy_overload_heap_shedding", "istio/envoy", "WARN", False,
      "overload manager: heap size {heap_mb}MiB exceeded 0.95 of max_heap_size_bytes; activating envoy.overload_actions.stop_accepting_requests",
      "{svc}'s Envoy sidecar started shedding load because its heap neared the configured maximum."),
    T("prometheus_tsdb_mmap_cannot_allocate", "prometheus", "ERROR", True,
      "level=error component=tsdb msg=\"compaction failed\" err=\"mmap files: cannot allocate memory\"",
      "Prometheus TSDB compaction failed because mmap could not allocate memory.", svc="prometheus-{ns}"),
    T("fluentbit_mem_buf_limit_paused", "fluent-bit", "WARN", False,
      "[warn] [input] tail.0 paused (mem buf overlimit {mbl}M) for {svc} container logs",
      "The Fluent Bit tail input for {svc} hit its Mem_Buf_Limit and paused ingestion.", svc="fluent-bit"),
    T("nodejs_heap_snapshot_near_limit", "node/v8", "WARN", False,
      "Heap usage {pct}% of --max-old-space-size={old}MB; writing heap snapshot Heap-<PID>.heapsnapshot",
      "{svc}'s Node.js heap is close to its limit, the precursor to a heap-out-of-memory crash."),
]

# ---------------------------------------------------------------- Bin 4: network timeout (no DB ports/drivers)
BIN4 = [
    T("alb_target_timeout_504", "aws/alb", "ERROR", True,
      "type=https elb_status_code=504 target_status_code=- target_processing_time=-1 error_reason=Target.Timeout target=<IP>:{port} request=\"POST https://api.example.com:443/{path} HTTP/1.1\"",
      "The ALB returned 504 because the {svc} target did not respond within the idle timeout."),
    T("alb_504_gateway_timeout_target_group", "aws/alb", "ERROR", True,
      "HTTP 504 Gateway Timeout from target group {svc}-tg (<RESOURCE_ID>): target <IP>:{port} exceeded idle timeout of {s}s",
      "{svc} took longer than the ALB idle timeout to answer, so the load balancer timed out."),
    T("nlb_idle_timeout_tcp_reset", "aws/nlb", "WARN", False,
      "TCP flow to target <IP>:{port} reset by NLB after 350s idle timeout (listener <RESOURCE_ID>)",
      "The NLB reset {svc}'s long-idle TCP flow after its fixed 350 s idle timeout."),
    T("apigw_integration_timeout_29s", "aws/api-gateway", "ERROR", True,
      "Execution failed due to a timeout error: integration latency 29000 ms exceeded for route POST /{path} (stage prod)",
      "API Gateway timed out the {svc} integration at the 29 s hard limit."),
    T("cloudfront_origin_read_timeout", "aws/cloudfront", "ERROR", True,
      "x-edge-result-type=Error x-edge-detailed-result-type=OriginReadTimeout sc-status=504 x-host-header={svc}.example.com cs-uri-stem=/{path}",
      "CloudFront gave up waiting for the {svc} origin to send a response."),
    T("envoy_access_log_504_ut", "istio/envoy", "ERROR", True,
      "\"POST /{path} HTTP/2\" 504 UT upstream_request_timeout - \"-\" 0 24 {ms} - \"<IP>\" \"grpc-go/1.58.3\" \"<UUID>\" \"{svc}.{ns}.svc.cluster.local:{port}\" outbound|{port}||{svc}.{ns}.svc.cluster.local",
      "Envoy returned 504 UT because {svc} did not answer within the route timeout."),
    T("envoy_access_log_503_uf_connect_timeout", "istio/envoy", "ERROR", True,
      "\"GET /{path} HTTP/1.1\" 503 UF,URX upstream_reset_before_response_started{{connection_timeout}} - \"-\" 0 91 {ms} - \"<IP>\" \"okhttp/4.12.0\" \"<UUID>\" \"{svc}.{ns}:{port}\"",
      "Envoy could not open a connection to {svc} within the cluster connect timeout."),
    T("envoy_upstream_request_timeout_body", "istio/envoy", "ERROR", True,
      "upstream request timeout (route timeout {s}s exceeded calling {svc}.{ns}.svc.cluster.local:{port})",
      "The sidecar timed out a request to {svc} after the configured route timeout."),
    T("istio_outlier_ejection_gateway_errors", "istio/envoy", "WARN", False,
      "outlier_detection: ejected host <IP>:{port} from cluster outbound|{port}||{svc}.{ns}.svc.cluster.local after 5 consecutive gateway errors (504)",
      "Istio ejected a {svc} endpoint after repeated upstream timeouts."),
    T("coredns_cluster_lookup_io_timeout", "k8s/coredns", "ERROR", True,
      "[ERROR] plugin/errors: 2 {svc}.{ns}.svc.cluster.local. A: read udp <IP>:{eport}-><IP>:53: i/o timeout",
      "CoreDNS timed out resolving the in-cluster name for {svc}.", svc="coredns"),
    T("coredns_forward_upstream_io_timeout", "k8s/coredns", "ERROR", True,
      "[ERROR] plugin/errors: 2 {ext}. AAAA: read udp <IP>:{eport}-><IP>:53: i/o timeout",
      "CoreDNS timed out forwarding an external lookup for {ext} to the upstream resolver.", svc="coredns"),
    T("systemd_resolved_query_timeout", "systemd-resolved", "WARN", True,
      "DNS query for {ext} IN A timed out after 5s; using degraded feature set UDP instead of UDP+EDNS0 for DNS server <IP>",
      "The host resolver timed out querying its DNS server for {ext}.", svc="systemd-resolved"),
    T("node_getaddrinfo_eai_again", "node/runtime", "ERROR", True,
      "Error: getaddrinfo EAI_AGAIN {svc}.{ns}.svc.cluster.local at GetAddrInfoReqWrap.onlookup [as oncomplete] (node:dns:107:26)",
      "A temporary DNS failure prevented resolving {svc}."),
    T("kubelet_readiness_probe_deadline", "k8s/kubelet", "WARN", True,
      "Readiness probe failed: Get \"http://<IP>:{port}/healthz\": context deadline exceeded (Client.Timeout exceeded while awaiting headers)",
      "{svc} did not answer its readiness probe before the probe timeout."),
    T("kubelet_liveness_probe_deadline_restart", "k8s/kubelet", "WARN", True,
      "Liveness probe failed: Get \"http://<IP>:{port}/livez\": context deadline exceeded; container {container} will be restarted",
      "{svc} missed its liveness probe deadline, so the kubelet restarted it."),
    T("kubelet_grpc_probe_connect_timeout", "k8s/kubelet", "WARN", True,
      "Readiness probe failed: timeout: failed to connect service \"<IP>:{port}\" within 1s",
      "The kubelet's gRPC probe could not connect to {svc} within its 1 s timeout."),
    T("nginx_upstream_timed_out_reading_header", "nginx/ingress", "ERROR", True,
      "upstream timed out (110: Connection timed out) while reading response header from upstream, client: <IP>, server: api.example.com, request: \"POST /{path} HTTP/1.1\", upstream: \"http://<IP>:{port}/{path}\"",
      "NGINX timed out waiting for {svc} to send response headers (proxy_read_timeout)."),
    T("nginx_upstream_timed_out_connecting", "nginx/ingress", "ERROR", True,
      "upstream timed out (110: Connection timed out) while connecting to upstream, client: <IP>, server: {svc}.example.com, request: \"GET /{path} HTTP/1.1\", upstream: \"http://<IP>:{port}/\"",
      "NGINX could not establish a TCP connection to {svc} within proxy_connect_timeout."),
    T("nginx_no_live_upstreams", "nginx/ingress", "ERROR", False,
      "no live upstreams while connecting to upstream, client: <IP>, request: \"GET /{path} HTTP/1.1\", upstream: \"http://{ns}-{svc}-{port}/{path}\"",
      "NGINX marked every {svc} upstream as failed after repeated timeouts."),
    T("go_grpc_deadline_exceeded", "go/grpc", "ERROR", True,
      "rpc error: code = DeadlineExceeded desc = context deadline exceeded (method /{grpc_pkg}.{grpc_svc}/Get{thing}, timeout {ms}ms)",
      "A gRPC call from {svc} to {grpc_svc} exceeded its {ms} ms deadline."),
    T("go_grpc_unavailable_dial_io_timeout", "go/grpc", "ERROR", True,
      "rpc error: code = Unavailable desc = connection error: desc = \"transport: Error while dialing: dial tcp <IP>:{port}: i/o timeout\"",
      "{svc} timed out dialing its gRPC upstream."),
    T("java_grpc_deadline_exceeded", "java/grpc", "ERROR", True,
      "io.grpc.StatusRuntimeException: DEADLINE_EXCEEDED: deadline exceeded after {secf}s. [remote_addr={svc}.{ns}.svc.cluster.local/<IP>:{port}]",
      "A Java gRPC client timed out waiting for {svc}."),
    T("urllib3_connect_timeout_error", "python/urllib3", "ERROR", True,
      "urllib3.exceptions.ConnectTimeoutError: (<urllib3.connection.HTTPConnection object at <UUID>>, 'Connection to {svc}.{ns}.svc.cluster.local timed out. (connect timeout={s})')",
      "A Python client could not open a TCP connection to {svc} within the connect timeout."),
    T("requests_read_timeout", "python/requests", "ERROR", True,
      "requests.exceptions.ReadTimeout: HTTPConnectionPool(host='{svc}.{ns}.svc.cluster.local', port={port}): Read timed out. (read timeout={s})",
      "{svc} accepted the connection but did not send a response within the read timeout."),
    T("okhttp_socket_timeout", "java/okhttp", "ERROR", True,
      "java.net.SocketTimeoutException: timeout calling http://{svc}.{ns}:{port}/{path} (readTimeout={ms}ms)",
      "An OkHttp call to {svc} timed out waiting for response bytes."),
    T("feign_retryable_read_timed_out", "java/spring-cloud", "ERROR", True,
      "feign.RetryableException: Read timed out executing GET http://{svc}/{path}",
      "A Feign client timed out reading the response from {svc}."),
    T("axios_timeout_econnaborted", "node/axios", "ERROR", True,
      "AxiosError: timeout of {ms}ms exceeded (code=ECONNABORTED) GET http://{svc}.{ns}.svc.cluster.local:{port}/{path}",
      "An Axios request to {svc} exceeded its {ms} ms timeout."),
    T("botocore_connect_timeout_endpoint", "aws/sdk-python", "ERROR", True,
      "botocore.exceptions.ConnectTimeoutError: Connect timeout on endpoint URL: \"https://sqs.{region}.amazonaws.com/\"",
      "{svc} could not reach the regional SQS endpoint, typically from missing NAT/VPC-endpoint routing."),
    T("vpc_endpoint_sts_connect_timeout", "aws/sdk-java", "ERROR", True,
      "SdkClientException: Unable to execute HTTP request: Connect to sts.{region}.amazonaws.com:443 [sts.{region}.amazonaws.com/<IP>] failed: connect timed out (via <RESOURCE_ID>)",
      "{svc} timed out connecting to the STS endpoint through its VPC interface endpoint."),
]

# ---------------------------------------------------------------- Bin 5: configuration error
BIN5 = [
    T("k8s_createcontainerconfigerror_configmap_key", "k8s/kubelet", "ERROR", True,
      "Error: CreateContainerConfigError: couldn't find key {key} in ConfigMap {ns}/{svc}-config",
      "{svc} could not start because its Deployment references a key missing from the ConfigMap."),
    T("k8s_createcontainerconfigerror_secret_missing", "k8s/kubelet", "ERROR", True,
      "Error: CreateContainerConfigError: secret \"{svc}-credentials\" not found",
      "{svc}'s pod references a Secret that does not exist in namespace {ns}."),
    T("nginx_emerg_unknown_directive", "nginx", "FATAL", True,
      "[emerg] <PID>#<PID>: unknown directive \"{directive}\" in /etc/nginx/conf.d/{svc}.conf:{line}",
      "NGINX refused to start because {svc}.conf contains a misspelled directive."),
    T("nginx_emerg_host_not_found_upstream", "nginx", "FATAL", True,
      "[emerg] <PID>#<PID>: host not found in upstream \"{svc}:{port}\" in /etc/nginx/conf.d/default.conf:{line}",
      "NGINX failed config validation because the upstream host for {svc} does not resolve."),
    T("systemd_failed_load_environment_files", "systemd", "ERROR", True,
      "{svc}.service: Failed to load environment files: No such file or directory (EnvironmentFile=/etc/{svc}/{svc}.env)",
      "systemd could not start {svc} because its EnvironmentFile is missing."),
    T("helm_values_schema_validation_failed", "helm", "ERROR", True,
      "Error: UPGRADE FAILED: values don't meet the specifications of the schema(s) in the following chart(s): {svc}: - {field}: Invalid type. Expected: integer, given: string",
      "The Helm release for {svc} failed values.schema.json validation."),
    T("kubectl_unknown_field_validation_error", "k8s/apiserver", "ERROR", True,
      "error validating \"deploy/{svc}.yaml\": error validating data: ValidationError(Deployment.spec.template.spec.containers[0]): unknown field \"{badfield}\" in io.k8s.api.core.v1.Container",
      "The {svc} manifest was rejected because it contains an unknown container field."),
    T("pydantic_settings_missing_env", "python/app", "FATAL", True,
      "pydantic_core._pydantic_core.ValidationError: 1 validation error for Settings {env} Field required [type=missing, input_type=dict]",
      "{svc} aborted at startup because the required {env} environment variable is unset."),
    T("node_missing_required_env", "node/app", "FATAL", True,
      "Error: Missing required environment variable: {env} at loadConfig (/app/dist/config.js:{line}:11)",
      "{svc} exited during startup because {env} was not provided."),
    T("spring_could_not_resolve_placeholder", "jvm/spring-boot", "ERROR", True,
      "java.lang.IllegalArgumentException: Could not resolve placeholder '{prop}' in value \"${{{prop}}}\"",
      "{svc}'s Spring context failed to start because property {prop} is not defined."),
    T("go_envconfig_required_key_missing", "go/app", "FATAL", True,
      "panic: envconfig: required key {env} missing value",
      "{svc} panicked at startup because the required {env} setting is missing."),
]

BIN_SPECS = [
    ("02_database_connection_failure.csv", "Database connection failure", BIN2),
    ("03_memory_exhaustion.csv", "Memory exhaustion", BIN3),
    ("04_network_timeout.csv", "Network timeout", BIN4),
    ("05_configuration_error.csv", "Configuration error", BIN5),
]

# ---------------------------------------------------------------- validation patterns
LEAKS = {
    "ip": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    "account_id": re.compile(r"(?<!\d)\d{12}(?!\d)"),
    "access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "resource_id": re.compile(r"\b(?:sg|subnet|vpc|vpce|ami|snap|vol|eni|igw|rtb|nat|i|db|cluster)-[0-9a-f]{8,17}\b"),
}
BIN4_DB = re.compile(r"\b(?:3306|5432|6379|27017)\b|mongo|mysql|postgres|redis|jdbc|hikari|psycopg|sqlalchemy", re.I)


def ts_for(rng):
    start = datetime(2024, 2, 1, tzinfo=timezone.utc)
    t = start + timedelta(seconds=rng.randint(0, 300 * 86400))
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{rng.randint(0, 999):03d}Z"


def conf(key, explicit):
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16)
    lo, hi = EXPLICIT if explicit else INDIRECT
    return f"{lo + (h % 1000) / 999 * (hi - lo):.2f}"


def variants(fname, category, tpl, taken):
    """Up to CAP unique rows for one template (deterministic; retries on collisions)."""
    out = []
    for v in range(CAP):
        for attempt in range(20):
            rng = random.Random(f"{fname}|{tpl['slug']}|{v}|{attempt}")
            c = make_ctx(rng)
            svc = tpl["svc"].format(**c)
            msg = tpl["msg"].format(**c)
            text = f"{ts_for(rng)} [{tpl['source']}] service={svc} | level={tpl['level']} | msg={msg}"
            if text not in taken:
                break
        else:
            raise SystemExit(f"could not make a unique row for {tpl['slug']}")
        taken.add(text)
        c["svc"] = svc
        out.append({
            "log_text": text, "category": category,
            "reason": tpl["reason"].format(**c),
            "confidence": conf(text, tpl["explicit"]),
            "source_template": tpl["slug"],
        })
    return out


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    prov = read_csv(PROVENANCE)
    prov_texts = {r["log_text"] for r in prov}
    summary = []
    for fname, category, templates in BIN_SPECS:
        path = BINS / fname
        existing = read_csv(path)
        need = TARGET - len(existing)
        slugs = [t["slug"] for t in templates]
        assert len(slugs) == len(set(slugs)), f"duplicate template slug in {fname}"
        clash = set(slugs) & {r["source_template"] for r in existing if r["log_text"] not in prov_texts}
        assert not clash, f"synthetic slugs collide with real templates in {fname}: {clash}"
        if need <= 0:
            summary.append((fname, len(existing), 0))
            continue
        taken = {r["log_text"] for r in existing}
        pools = [variants(fname, category, t, taken) for t in templates]
        new = []
        for rnd in range(CAP):                       # round-robin: spread rows evenly over templates
            for pool in pools:
                if len(new) >= need:
                    break
                new.append(pool[rnd])
        assert len(new) == need, f"{fname}: only {len(new)} of {need} rows available"
        for r in new:                                 # validation before writing anything
            for name, pat in LEAKS.items():
                assert not pat.search(r["log_text"]), f"{name} leak: {r['log_text']}"
            assert "\n" not in r["log_text"] and re.search(r"\| level=(ERROR|WARN|FATAL) \|", r["log_text"])
            if fname.startswith("04"):
                assert not BIN4_DB.search(r["log_text"]), f"DB reference in Bin 4: {r['log_text']}"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(existing + new)
        prov += [{"bin_file": fname, "source_template": r["source_template"], "log_text": r["log_text"],
                  "generator": "scripts/fill_remaining_shortfalls.py"} for r in new]
        used = len({r["source_template"] for r in new})
        summary.append((fname, len(existing), len(new), used))
    with open(PROVENANCE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin_file", "source_template", "log_text", "generator"])
        w.writeheader()
        w.writerows(prov)
    print("Synthetic fill (rows appended are listed in curated_bins/provenance/synthetic_rows.csv):")
    for s in summary:
        print(f"   {s[0]:<38} kept={s[1]:>4}  appended={s[2]:>4}" + (f"  from {s[3]} new templates" if len(s) > 3 else ""))
    print(f"   provenance file: {len(prov)} synthetic rows recorded")


if __name__ == "__main__":
    sys.exit(main())
