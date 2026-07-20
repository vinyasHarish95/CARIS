# Deployment

CARIS is a Flask + Postgres (psycopg3) app.

It can be deployed on a PaaS or on a manually configured VM. The instructions
below describe the VM path.

---

## VM Specs

Azure VM.

- Canada Central
- Debian 12 x64
- Standard B2als v2 (2 vcpus, 4 GiB memory)
- 30 GiB Premium SSD LRS; 120 IOPS

---

## OS Setup

Basic updates:
```
sudo apt update
sudo apt upgrade -y
sudo apt autoremove -y
```

Install Snapcraft (needed for certbot later):
```
sudo apt install snapd -y
sudo snap install hello-world
sudo snap refresh
```

Install curl and nginx:
```
sudo apt install curl nginx -y
```

Set up nginx:
```
sudo nano /etc/nginx/sites-available/caris
```

Add:
```
server {
	listen 80;
	server_name caris.canadacentral.cloudapp.azure.com;
	client_max_body_size 30m;

	location / {
		proxy_pass http://127.0.0.1:5000;
		proxy_set_header Host $host;
	}

	location /acs/media {
		proxy_pass http://127.0.0.1:8765;
		proxy_http_version 1.1;
		proxy_set_header Upgrade $http_upgrade;
		proxy_set_header Connection "upgrade";
		proxy_set_header Host $host;
	}
}
```

```
sudo ln -s /etc/nginx/sites-available/caris /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

Install certbot:
```
sudo apt remove certbot -y
sudo snap install --classic certbot
sudo ln -s /snap/bin/certbot /usr/local/bin/certbot
sudo certbot --nginx -d caris.canadacentral.cloudapp.azure.com
```

Install ufw:
```
sudo apt install ufw -y
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw limit ssh
sudo ufw allow "Nginx HTTP"
sudo ufw allow "Nginx HTTPS"
sudo ufw enable
```

Test certbot auto-renew:
```
sudo certbot renew --dry-run
```

Create a swapfile:
```
sudo fallocate -l 1G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
sudo nano /etc/fstab
```

Add:
```
/swapfile none swap defaults 0 0
```

---

## Postgres Setup

```
sudo apt install postgresql postgresql-contrib -y
```

---

## User Setup

```
sudo adduser flaskapp
sudo -u postgres createuser flaskapp
sudo -u postgres createdb -O flaskapp flaskdb
sudo systemctl reload postgresql
sudo su - flaskapp
cd ~
cat > .env <<'EOF'
OPENAI_API_KEY=sk-your-openai-api-key
POSTGRES_URL=postgresql://flaskapp@/flaskdb
CARIS_LOG_LEVEL=INFO
CARIS_HOST=127.0.0.1
CARIS_PORT=5000
CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT=true
CARIS_SESSION_COOKIE_SECURE=true
CARIS_WAITRESS_THREADS=16
CARIS_SIMPLE_CHAT_JOB_WORKERS=4
CARIS_SIMPLE_CHAT_MAX_QUEUED_JOBS=8
CARIS_SIMPLE_CHAT_MAX_QUEUE_WAIT_SECONDS=3600
CARIS_SIMPLE_CHAT_JOB_TIMEOUT_SECONDS=1200
CARIS_TTS_JOB_WORKERS=2
CARIS_POSTGRES_POOL_MIN_SIZE=1
CARIS_POSTGRES_POOL_MAX_SIZE=8
CARIS_POSTGRES_CONNECT_TIMEOUT_SECONDS=30
CARIS_POSTGRES_POOL_TIMEOUT_SECONDS=60
CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS=900
CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS=120
CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS=300
CARIS_OPENAI_TIMEOUT_SECONDS=300
CARIS_OPENAI_MAX_RETRIES=1
CARIS_VOICE_ENABLED=false
CARIS_PUBLIC_BASE_URL=https://caris.canadacentral.cloudapp.azure.com
CARIS_ACS_CALLBACK_URL=https://caris.canadacentral.cloudapp.azure.com/acs/callback
CARIS_ACS_MEDIA_WS_URL=wss://caris.canadacentral.cloudapp.azure.com/acs/media
CARIS_ACS_CONNECTION_STRING=endpoint=https://your-acs-resource.communication.azure.com/;accesskey=placeholder
CARIS_ACS_PHONE_NUMBER=+14165551234
CARIS_ACS_RESOURCE_ID=/subscriptions/placeholder/resourceGroups/placeholder/providers/Microsoft.Communication/communicationServices/placeholder
CARIS_ACS_MEDIA_TOKEN_SECRET=replace-with-random-32-plus-byte-secret
CARIS_ACS_WEBHOOK_AUTH_REQUIRED=true
CARIS_ACS_WEBSOCKET_AUTH_REQUIRED=true
CARIS_ACS_MEDIA_GATEWAY_HOST=127.0.0.1
CARIS_ACS_MEDIA_GATEWAY_PORT=8765
CARIS_ACS_CONNECTION_TIMEOUT_SECONDS=30
CARIS_ACS_READ_TIMEOUT_SECONDS=120
CARIS_ACS_RETRY_TOTAL=3
CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS=600
EOF
```

Replace `OPENAI_API_KEY` before starting the app. `CARIS_SESSION_COOKIE_SECURE`
should stay `true` for the nginx/HTTPS deployment above; set it to `false` only
for direct local HTTP development.

Every variable in `.env.example` must be present and non-empty (`_env.py`
validates the full set at startup), so the ACS entries above are included with
placeholder values even while `CARIS_VOICE_ENABLED=false`. The gateway
host/port still configure the (idle) media gateway process; the other ACS
values are not exercised until voice is enabled.

The worker and Postgres pool values above are sized for the small single-VM
deployment where Flask and the ACS media gateway both use the same local
Postgres instance. Each process owns its own pool, so raising
`CARIS_POSTGRES_POOL_MAX_SIZE` multiplies total possible database connections.
Increase these values only with matching Postgres capacity.

Enable phone calls only after the ACS number, callbacks, and media gateway are
configured: set `CARIS_VOICE_ENABLED=true` and replace the placeholder
`CARIS_PUBLIC_BASE_URL`, `CARIS_ACS_CALLBACK_URL`, `CARIS_ACS_MEDIA_WS_URL`,
`CARIS_ACS_CONNECTION_STRING`, `CARIS_ACS_PHONE_NUMBER`,
`CARIS_ACS_RESOURCE_ID`, and `CARIS_ACS_MEDIA_TOKEN_SECRET` values with the
real ones.

`CARIS_ACS_RESOURCE_ID` is the ACS resource's full Azure resource ID. Copy it
from Azure's resource JSON/properties rather than inventing the string. ACS JWT
validation accepts this value, the ACS endpoint from
`CARIS_ACS_CONNECTION_STRING`, and the fixed ACS Call Automation service
audience used by callback/media tokens. The runtime normalizes Azure resource ID
casing and ACS endpoint URL casing/trailing slash before comparison.

If `CARIS_ACS_MEDIA_TOKEN_SECRET` is unset, both processes fall back to the
shared Flask `.secret_key` file so media tokens still verify across processes;
first-boot creation of that file is exclusive-create with a losing-process
re-read, so the supervisor starting both children at once cannot mint two
different keys. Production should set an explicit secret. Voice SimpleChat
turns run under
`CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS` (default 600), a deliberately shorter
deadline than the browser job timeout because callers wait live on hold audio.

For local tunnel development, point `CARIS_PUBLIC_BASE_URL`,
`CARIS_ACS_CALLBACK_URL`, and `CARIS_ACS_MEDIA_WS_URL` at the tunnel's HTTPS/WSS
URLs. `CARIS_ACS_WEBHOOK_AUTH_REQUIRED=false` and
`CARIS_ACS_WEBSOCKET_AUTH_REQUIRED=false` may be used only for local tunnel
debugging when ACS JWT headers are not available through the test path.

Install uv for the app user:
```
curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
~/.local/bin/uv --version
```

---

## pgvector

(specific for Debian 12; some package setup lines may be unnecessary if the
repository is already configured)
```
sudo apt install -y postgresql-common ca-certificates
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh
sudo apt update
apt-cache policy postgresql-15-pgvector
sudo apt install -y postgresql-15-pgvector
sudo apt upgrade -y
sudo apt autoremove -y
```

Enable `pgvector`:
```
sudo -u postgres psql -d flaskdb -c "CREATE EXTENSION IF NOT EXISTS vector;"
sudo -u postgres psql -d flaskdb -c "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
```

---

## App Runtime

CARIS uses uv-native project dependency management. Direct dependencies are
declared with exact pinned versions in `pyproject.toml`; `requirements.txt` is
not used. The committed `uv.lock` records the resolved transitive dependency set
for reproducible deployments, and should be updated together with
`pyproject.toml` whenever dependencies change.

Run the production supervisor from the deployed project directory as
`flaskapp`:
```
~/.local/bin/uv run python -m utils.process_supervisor
```

The supervisor starts `backend.entrypoint` and `backend.voice_media_gateway` as
sibling child processes, restarts either child after a crash with capped
exponential backoff, and forwards shutdown signals to both. It makes no system
changes and installs no boot hook; a VM reboot or failure of the supervisor
itself still requires an operator to start it. By default the gateway listens
on `127.0.0.1:8765`; nginx exposes it at `/acs/media` with WebSocket upgrade
headers. The Flask app continues to serve ordinary HTTP routes, including
`/acs/events` and `/acs/callback`, on port 5000. With voice disabled the gateway
simply idles because the Flask app never answers calls or mints media URLs.

The ad-hoc `utils/deploy.py` VM helper starts, stops, restarts, and tails the
supervised runtime. The supervisor writes `supervisor.log`, Flask writes
`server.log`, and the media gateway writes `media-gateway.log`; each retains a
20 MiB current file plus two backups. The `nohup` bootstrap log is truncated on
every supervisor start and captures failures before the supervisor's own
logging is ready, plus at most one diagnostic if the rotating supervisor log
later becomes unavailable. Everything runs as `flaskapp`, not as systemd
services. Supervisor control-flow logging uses a bounded asynchronous writer so
a stalled log filesystem cannot freeze child monitoring or signal handling;
child log writers are daemonized and log shutdown uses bounded waits for the
same reason.
Child stdout is forwarded from each live pipe as soon as bytes are available,
so flushed startup and request diagnostics appear in the service logs without
waiting for a large read buffer or process exit. ACS events also emit compact,
privacy-safe JSON summaries to `server.log` or `media-gateway.log`, depending on
which process handled the event. Full structured event details remain in
Postgres `rag_logs`; console summaries exclude transcripts, phone-number
identifiers, provider contexts/tokens, and arbitrary nested details.
For a supervised release, deployment startup is successful only when the
supervisor and both managed children are alive by the end of a bounded
60-second child-startup check and the same child process IDs have remained alive
for 10 continuous seconds within that window. The window allows `uv run` to
finish normal environment synchronization while preventing a briefly visible or
restarted crash-looping child from making an unstable release appear healthy.
When a newly launched release cannot satisfy that stability check, the
supervisor is stopped and the release is treated as failed so the deploy helper
can restore the prior release. New deployment archives must contain the
supervisor and both managed child entry points; the legacy direct-launch path
exists only so a rollback to a release from before the supervisor remains
recoverable. The selected archive must also contain the tracked
`cache/rag.sqlite3` repository cache. Archive validation fails before upload
when it is absent so a production bootstrap cannot silently discard completed
page-ingestion work.

Full deploys also synchronize `/etc/nginx/conf.d/caris_limits.conf` with the
30 MiB request-body limit used by Flask/Waitress. The update is atomic and
idempotent: the helper validates the existing nginx configuration, writes the
managed include, runs `nginx -t`, reloads nginx, and restores the prior file if
validation or reload fails. The management menu exposes the same sync as a
standalone operation.

The menu log view shows the last 300 lines of each service log by default so
tracebacks from ACS webhook retries are not truncated to the point of losing the
underlying error message.

---

## Creating Login Users

Create CARIS login accounts (including the first admin) as `flaskapp` from the
deployed project directory. The CLI prompts for a password:

```
~/.local/bin/uv run python -m backend.users_cli create-admin <username>
~/.local/bin/uv run python -m backend.users_cli create-user <username> --role user
```

---

## References

- https://docs.astral.sh/uv/getting-started/installation/
- https://docs.astral.sh/uv/guides/projects/
- https://snapcraft.io/docs/tutorials/install-the-daemon/debian/
- https://www.digitalocean.com/community/tutorials/how-to-install-nginx-on-debian-11
- https://certbot.eff.org/instructions?ws=nginx&os=snap
- https://www.digitalocean.com/community/tutorials/how-to-set-up-a-firewall-with-ufw-on-ubuntu
- https://linuxize.com/post/create-a-linux-swap-file/
- https://www.digitalocean.com/community/tutorials/how-to-install-postgresql-on-ubuntu-22-04-quickstart
