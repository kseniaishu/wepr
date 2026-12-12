#!/usr/bin/env bash
#
# Render the Smart Move "Orbital" site (v2) to static HTML for the demo subdomain.
#
# Why static rather than the PHP app:
#
#   The source protects two directories with `.htaccess` files containing
#   `Deny from all`. That is an Apache directive and Caddy does not read
#   `.htaccess` at all — it ignores the files silently and serves the
#   directories normally. Deploying the PHP app behind Caddy without
#   rewriting both rules publishes `data/submissions.log` (every enquiry, with
#   names and email addresses) and puts `lib/config.php` — which holds a Gmail
#   app password — one path-matching mistake away from being served as text.
#
#   Three of the four pages are pure templating: an include and a $pageTitle.
#   Only contact.php does server-side work. So exporting removes a PHP-FPM
#   container, the config file, the submissions log and both `.htaccess`
#   dependencies, in exchange for a contact form that nobody clicking from a CV
#   will submit anyway. The form markup is kept and intercepted (see demo.js)
#   so the design is still visible and the visitor is told plainly.
#
# Usage:  deploy/export-smartmove.sh [source-dir]
#
set -euo pipefail

SRC="${1:-/Applications/XAMPP/xamppfiles/htdocs/smart_move}"
VER="v2"                                    # "Orbital" — the futuristic one
PHP="${PHP_BIN:-/Applications/XAMPP/bin/php}"
OUT="$(cd "$(dirname "$0")" && pwd)/sites/smartmove"

PAGES=(index about services contact)

# Only what v2 actually references. The 80 MB and 16 MB videos in the source
# assets/ belong to the other two design versions and must not be copied.
ASSETS_COPY=(world.svg network-arcs.jpg)
ASSET_BIG="network-data-structure.jpg"      # 4.7 MB as supplied; recompressed below

[[ -x "$PHP" ]] || { echo "No PHP binary at $PHP (override with PHP_BIN=)" >&2; exit 1; }
[[ -d "$SRC/$VER" ]] || { echo "No $VER in $SRC" >&2; exit 1; }

echo "→ exporting $SRC/$VER to $OUT"
rm -rf "$OUT"
mkdir -p "$OUT/assets"

# 1. Render each page. __DIR__ is used throughout the source, so the working
#    directory does not matter. A GET with no POST body leaves the contact
#    handler in its empty state and writes nothing.
for p in "${PAGES[@]}"; do
	"$PHP" -f "$SRC/$VER/$p.php" > "$OUT/$p.html"
	# A fatal error still exits 0 in some PHP builds, so check the output.
	grep -qi "<?php\|Fatal error" "$OUT/$p.html" && {
		echo "render of $p.php produced PHP source or a fatal error" >&2; exit 1; }
done

# 2. Static sites have no .php to link to.
perl -pi -e 's/\b(index|about|services|contact)\.php\b/$1.html/g' "$OUT"/*.html

# 3. The pages and planet.js reach up to the shared assets/ directory; the
#    export has its own copy one level shallower.
perl -pi -e 's{\.\./assets/}{assets/}g' "$OUT"/*.html

# 4. Assets. The big JPEG is the whole page weight on an otherwise
#    canvas-drawn site, so it is resized and recompressed rather than copied.
for a in "${ASSETS_COPY[@]}"; do cp "$SRC/assets/$a" "$OUT/assets/$a"; done
if [[ -f "$SRC/assets/$ASSET_BIG" ]]; then
	sips -Z 1920 -s format jpeg -s formatOptions 70 \
		"$SRC/assets/$ASSET_BIG" --out "$OUT/assets/$ASSET_BIG" >/dev/null
fi

cp -R "$SRC/$VER/css" "$OUT/css"
cp -R "$SRC/$VER/js"  "$OUT/js"
perl -pi -e 's{\.\./assets/}{assets/}g' "$OUT"/js/*.js "$OUT"/css/*.css

# 5. The demo is a copy of a real company's site. It must not compete with
#    their own domain in search results, and a visitor must not mistake it for
#    the live site.
perl -pi -e 's{<meta charset="UTF-8">}{<meta charset="UTF-8">\n<meta name="robots" content="noindex, nofollow">}' "$OUT"/*.html

# 6. The form keeps its markup and is intercepted. A separate file rather than
#    an inline <script> so the Caddy CSP can stay script-src 'self'.
cat > "$OUT/js/demo.js" <<'JS'
/* Static demo build: the contact form has no server behind it.
   Intercept the submit, say so in the site's own alert style, and leave the
   fields filled so the design is still what gets looked at. */
document.addEventListener('submit', function (ev) {
	var form = ev.target.closest('form');
	if (!form) return;
	ev.preventDefault();

	if (form.dataset.demoNotified) return;
	form.dataset.demoNotified = '1';

	var note = document.createElement('div');
	note.className = 'alert ok';
	note.setAttribute('role', 'status');
	note.innerHTML =
		'<span><strong>This is a portfolio demo &mdash; nothing was sent.</strong> ' +
		'On the live site this form validates server-side and emails the ' +
		'enquiry to the company, keeping a copy so a mail failure cannot ' +
		'lose it.</span>';
	form.prepend(note);
	note.scrollIntoView({ behavior: 'smooth', block: 'center' });
});
JS

perl -pi -e 's{</body>}{<script src="js/demo.js"></script>\n</body>}' "$OUT/contact.html"

echo "✓ $(ls "$OUT"/*.html | wc -l | tr -d ' ') pages, $(du -sh "$OUT" | cut -f1) total"
du -sh "$OUT"/assets/* | sed 's/^/    /'
