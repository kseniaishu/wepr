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
      artifacts/         NOT in git; created by sync-artifacts.sh
        models/
        reports/
        processed/
        figures/
      sites/             in git; served off disk by Caddy
        landing/         belki.dev
        refcat/          refcat.belki.dev
```

**Both `artifacts/` and `sites/` live under `deploy/`, not beside it.** Compose
resolves relative volume paths against the directory holding the compose file,
so `./artifacts` in `deploy/compose.yaml` means `/srv/wepr/repo/deploy/artifacts`.
Put them a level higher and the bind mounts silently create empty directories:
the app boots, finds no models, and `/api/status` reports everything missing —
which looks like a failed sync rather than a wrong path. Check with
`docker compose -f deploy/compose.yaml config` if in doubt; it prints the
resolved absolute paths.

Three names on one box. Only `wepr` needs a process:

| Name | Served by | Source |
|---|---|---|
| `belki.dev` | Caddy, from disk | `deploy/sites/landing/` |
| `wepr.belki.dev` | `gunicorn` in the `wepr` container | this repository |
| `refcat.belki.dev` | Caddy, from disk | `deploy/sites/refcat/` |

The Smart Move site is hosted elsewhere by the client and is not served from
this box. `export-smartmove.sh` is kept because the reasoning behind exporting
it still applies wherever it lands — see below.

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
| A | `@` | the server's IPv4 |
| A | `www` | the server's IPv4 |
| A | `wepr` | the server's IPv4 |
| A | `refcat` | the server's IPv4 |
| AAAA | each of the above | the server's IPv6 (Hetzner gives you one) |

The apex record replaces whatever the registrar parked there; `belki.dev`
currently resolves to a Namecheap parking page, and that has to go or the
landing page is unreachable.

Wait for every name to resolve before starting Caddy:

```bash
for h in belki.dev www.belki.dev wepr.belki.dev refcat.belki.dev; do
	printf '%-24s %s\n' "$h" "$(dig +short "$h" A)"
done
```

Requesting a certificate for a name that does not resolve yet burns a Let's
Encrypt rate-limit attempt, and the limit is per registered domain — five
failures on `belki.dev` blocks all four names, not one.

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

**Static sites** — the landing page or the refcat write-up:

```bash
ssh deploy@<server> 'cd /srv/wepr/repo && git pull'
```

**After re-running the pipeline** — new models, metrics or figures:

```bash
deploy/sync-artifacts.sh deploy@<server>
ssh deploy@<server> 'cd /srv/wepr/repo && docker compose -f deploy/compose.yaml restart wepr'
```

The restart is required: the app loads everything once at startup by design, so a
running container will not notice new files on its own.

## The static sites

Two of the three names are plain files. Caddy serves them from `/srv/sites`,
mounted read-only into its container, and re-reads them per request — so a sync
needs no restart and no reload.

```bash
deploy/build-sites.sh     # stylesheet, card images, <img> dimensions
git add -A deploy/sites && git commit && git push
ssh deploy@<server> 'cd /srv/wepr/repo && git pull'
```

Both sites are committed, so **`git pull` is the deploy**. There is no rsync
step and nothing to restart: Caddy reads the files per request.

`export-smartmove.sh` is not part of this flow. It builds a static copy of the
Smart Move site for hosting elsewhere, and its output is gitignored.

`build-sites.sh` copies `sites/_shared/site.css` into each site and builds the
card images at 1200×675 from the top of each source screenshot, then writes the
real pixel dimensions back into the `<img>` tags so the cards reserve their
space and the page does not jump as images arrive.

### Why the Smart Move site is exported rather than run, wherever it lands

The source is PHP, and it protects two directories with `.htaccess` files
containing `Deny from all`.

**Caddy does not read `.htaccess`.** It ignores those files silently — no
warning, no error — and serves the directories normally. Putting that source
behind Caddy as-is publishes `data/submissions.log`, which holds every enquiry
with names and email addresses, and leaves `lib/config.php` and its Gmail app
password one path-matching mistake from being served as text.

Three of its four pages are pure templating — an include and a `$pageTitle`.
Only `contact.php` does server-side work. So exporting costs one contact form
that nobody clicking from a CV will submit, and removes a PHP-FPM container, a
credentials file, an enquiry log and both `.htaccess` dependencies. The form
markup is kept and intercepted by a small `demo.js`, which says plainly that
nothing was sent rather than failing silently.

The export is **not committed**: this repository is public and the site belongs
to a client. It is also **not deployed here** — the company hosts it itself.

Whoever serves it next inherits the `.htaccess` problem: if their web server is
not Apache, those two `Deny from all` files protect nothing, and the enquiry log
and the Gmail app password are exposed. That has to be rewritten for whatever
serves it.

If a portfolio copy is ever published on a domain that is not the company's, it
needs `X-Robots-Tag: noindex, nofollow` as well as the `<meta name="robots">`
each exported page already carries — the header covers the assets the meta tag
cannot, and the copy must not compete with the company's own site in search.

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

A project that is **just files** needs no service at all — a directory under
`sites/` and a block importing the shared snippet:

```
something.belki.dev {
	root * /srv/sites/something
	file_server
	import static_headers
}
```

If it is PHP, read "Why the Smart Move site is exported" above first. The
`.htaccess` trap applies to every Apache-era project that lands on this box.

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
- **The Caddyfile has not been validated by Caddy.** Docker is not installed
  where this was written, so the static-site blocks and the `static_headers`
  snippet are reasoned, not executed. Validate before the first reload, because
  an invalid config takes all three sites down together:

  ```bash
  docker compose -f deploy/compose.yaml exec caddy \
      caddy validate --config /etc/caddy/Caddyfile
  ```

- **Keep the `caddy_data` volume.** It holds the certificates. Deleting it means
  re-requesting them and risking Let's Encrypt rate limits.
- **The forecast is dated, and the archive runs about a week behind.** A deployed
  instance does not refresh itself; it serves what was last synced. That is the
  intended behaviour — every response carries `as_of`, `valid_for` and
  `lag_days` — but it does mean the dates stop moving until you re-run the
  pipeline and sync again.
