# Deploying wepr

One small VPS, Docker Compose, and Caddy in front for automatic HTTPS. The box is
expected to host other projects too, which is why Caddy is a shared service here
rather than something each project brings its own copy of: exactly one process
can hold ports 80 and 443.

Measured on the real app, so the sizing is not a guess:

| | |
|---|---|
| Resident memory, all processes | **213 MB** (master 154 MB, two workers 21 + 38 MB) |
| Startup | **~5 s** — 60 models loaded, 20 inference feature rows built |
| Per-request work | a dict lookup and a `predict` call |

The workers are small because `--preload` loads everything once in the parent and
forks, so the models are shared copy-on-write instead of each worker paying for
its own copy.

## The one real obstacle

**A clone of this repository cannot run the app.** Everything the serving layer
needs at startup is gitignored on purpose, because it is all reproducible:

| needed at startup | size | in a clone? |
|---|---|---|
| `models/` — 60 joblib artifacts | 804 KB | no |
| `reports/` — `metrics.json`, map and trend JSON | 300 KB | no |
| `data/processed/` — 20 city series | 15 MB | no |
| `app/static/figures/` — 68 PNGs | 16 MB | no |
| `data/grid/elevation.npz` | 16 KB | **yes, committed** |

About 32 MB. The host cannot regenerate it either: `scripts/fetch_data.py` is
roughly 40 rate-limited archive calls that take hours, which no sensible deploy
should attempt.

So the artifacts are **mounted at runtime** and shipped with
`deploy/sync-artifacts.sh`. The image stays small, the repository stays honest
about not committing generated files, and redeploying code does not mean moving
32 MB again.

An empty artifacts directory is a *supported* state, not a crash: the app boots,
serves the pages that need no model, and `/api/status` reports what is missing.

## Server layout

```
/srv/wepr/
  repo/                  git clone of this repository
    deploy/
      compose.yaml
      Caddyfile
    artifacts/           NOT in git; created by sync-artifacts.sh
      models/
      reports/
      processed/
      figures/
```

## First deploy

### 1. The server

A Hetzner CX22 (2 vCPU, 4 GB, ~€4.50/mo) in Nuremberg or Falkenstein is ample —
wepr needs about a fifth of that RAM, leaving the rest for other projects. Ubuntu
24.04 LTS.

Harden it before anything else is exposed:

```bash
# as root, on the server
adduser --disabled-password --gecos "" deploy
usermod -aG sudo deploy
rsync --archive --chown=deploy:deploy ~/.ssh /home/deploy/

# SSH keys only
sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config
systemctl restart ssh

ufw allow OpenSSH && ufw allow 80 && ufw allow 443 && ufw --force enable
apt update && apt install -y unattended-upgrades && dpkg-reconfigure -plow unattended-upgrades
```

Then Docker:

```bash
curl -fsSL https://get.docker.com | sh
usermod -aG docker deploy
```

### 2. DNS

`belki.dev` is registered at Namecheap. In **Advanced DNS**, add:

| Type | Host | Value |
|---|---|---|
| A | `wepr` | the server's IPv4 |
| AAAA | `wepr` | the server's IPv6 (Hetzner gives you one) |

Wait for `dig +short wepr.belki.dev` to return the server before starting Caddy —
requesting a certificate for a name that does not resolve yet burns a Let's
Encrypt rate-limit attempt.

**`.dev` is on the HSTS preload list**, so HTTPS is mandatory: browsers refuse
plain HTTP to this domain before a request is ever sent. Caddy obtains and renews
the certificate by itself, with no certbot and no renewal cron.

### 3. Code and artifacts

```bash
# on the server
sudo mkdir -p /srv/wepr && sudo chown deploy:deploy /srv/wepr
git clone https://github.com/kseniaishu/wepr.git /srv/wepr/repo

# from your laptop, in the project directory
deploy/sync-artifacts.sh deploy@<server-ip>
```

### 4. Start it

```bash
cd /srv/wepr/repo
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml logs -f
```

Then check it from outside:

```bash
curl -s https://wepr.belki.dev/api/health
curl -s https://wepr.belki.dev/api/status | head -20
```

`/api/status` is the one to read: it reports how many models loaded and names
anything missing.

## Updating

**Code only** — no artifact change:

```bash
ssh deploy@<server> 'cd /srv/wepr/repo && git pull && docker compose -f deploy/compose.yaml up -d --build'
```

**After re-running the pipeline** — new models, metrics or figures:

```bash
deploy/sync-artifacts.sh deploy@<server>
ssh deploy@<server> 'cd /srv/wepr/repo && docker compose -f deploy/compose.yaml restart wepr'
```

The restart is required: the app loads everything once at startup by design, so a
running container will not notice new files on its own.

## Adding another project to the same box

Add a service to `compose.yaml` and a block to the `Caddyfile`:

```
something.belki.dev {
	reverse_proxy something:3000
}
```

Then `docker compose -f deploy/compose.yaml up -d`. Caddy picks up the new name
and gets its certificate on first request. Do not publish ports on the
application containers — only Caddy binds 80 and 443, so nothing else is exposed
directly.

## Caveats

- **The image has not been built on this machine.** Docker was not installed
  where this was written, so the Dockerfile is reasoned rather than executed. The
  entry point it runs *was* verified: `gunicorn run:application` with
  `--preload --workers 2 --threads 4` serves `/`, `/city/<slug>`, `/map`,
  `/trends`, `/api/health`, `/api/status` and `/api/forecast/<slug>`, all `200`.
  Expect the first `--build` to need a small fix rather than none.
- **`pip install -e .` in the Dockerfile is load-bearing.** `wepr.paths.ROOT` is
  `Path(__file__).resolve().parents[2]`, three levels above the installed
  `paths.py`. Installed editable from `/app` that resolves to `/app` and every
  data path is right; installed normally the package lands in `site-packages` and
  `ROOT` points somewhere meaningless. Do not "tidy" that into a regular install.
- **Keep the `caddy_data` volume.** It holds the certificates. Deleting it means
  re-requesting them and risking Let's Encrypt rate limits.
- **The forecast is dated, and the archive runs about a week behind.** A deployed
  instance does not refresh itself; it serves what was last synced. That is the
  intended behaviour — every response carries `as_of`, `valid_for` and
  `lag_days` — but it does mean the dates stop moving until you re-run the
  pipeline and sync again.
