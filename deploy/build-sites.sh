#!/usr/bin/env bash
#
# Assemble the two hand-written static sites on this box: the apex landing page
# and the refcat project page.
#
# What this does that is worth knowing:
#
#   - Copies _shared/site.css into each site. Linking one copy across
#     subdomains would make every page wait on a second TLS handshake to a
#     different origin; a 6 KB duplicate is cheaper than that.
#   - Builds the three card images from sources committed under
#     _shared/cards/, so a fresh clone reproduces them with no other
#     repository and no generated artifacts present. The map card in
#     particular comes from a figure that lives in gitignored
#     app/static/figures, which a clone does not have.
#   - Writes the real pixel dimensions back into the <img> tags, so the cards
#     reserve their space before the images arrive and the page does not jump.
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SITES="$HERE/sites"
CARDS="$SITES/_shared/cards"

CARD_W=1200
CARD_H=675

px() { sips -g "$1" "$2" | awk -v k="$1" '$1 == k":" {print $2}'; }

# A 16:9 card cropped from the top of a source image. Top rather than centre:
# a centred crop of a tall screenshot lands in the middle of the page, which is
# never the part worth showing.
card_from_top() {
	local src="$1" dest="$2" tmp h
	tmp="$(mktemp -t card).png"
	sips --resampleWidth "$CARD_W" "$src" --out "$tmp" >/dev/null
	h="$(px pixelHeight "$tmp")"
	if (( h > CARD_H )); then
		sips -c "$CARD_H" "$CARD_W" --cropOffset 0 0 "$tmp" --out "$tmp" >/dev/null
	fi
	sips -s format jpeg -s formatOptions 74 "$tmp" --out "$dest" >/dev/null
	rm -f "$tmp"
}

# The map figure is a matplotlib page: a two-line title, the axes and colourbar,
# then five lines of method notes. At card size the text is illegible, so only
# the panel is kept. The bounds are fractions of the source height rather than
# pixel offsets, so re-running make_figures.py at a different figure size still
# crops in the right place.
card_map_panel() {
	local src="$1" dest="$2" tmp w h top keep
	tmp="$(mktemp -t card).png"
	w="$(px pixelWidth "$src")"; h="$(px pixelHeight "$src")"
	top=$(( h * 74 / 1000 ))          # below the title block
	keep=$(( h * 781 / 1000 ))        # down to the longitude axis, notes excluded
	sips -c "$keep" "$w" --cropOffset "$top" 0 "$src" --out "$tmp" >/dev/null
	sips --resampleWidth "$CARD_W" "$tmp" --out "$tmp" >/dev/null
	h="$(px pixelHeight "$tmp")"
	if (( h > CARD_H )); then
		sips -c "$CARD_H" "$CARD_W" --cropOffset 0 0 "$tmp" --out "$tmp" >/dev/null
	fi
	sips -s format jpeg -s formatOptions 80 "$tmp" --out "$dest" >/dev/null
	rm -f "$tmp"
}

# Rewrite width=/height= on the <img> whose src matches, to the file's real size.
stamp_dims() {
	local html="$1" src_attr="$2" img="$3"
	SRC_ATTR="$src_attr" W="$(px pixelWidth "$img")" H="$(px pixelHeight "$img")" perl -pi -e '
		my ($s, $w, $h) = ($ENV{SRC_ATTR}, $ENV{W}, $ENV{H});
		if (index($_, "src=\"$s\"") >= 0) {
			s/width="\d+"/width="$w"/;
			s/height="\d+"/height="$h"/;
		}
	' "$html"
}

echo "→ landing page"
mkdir -p "$SITES/landing/css" "$SITES/landing/img"
cp "$SITES/_shared/site.css" "$SITES/landing/css/site.css"

card_map_panel "$CARDS/wepr-map.png"        "$SITES/landing/img/wepr.jpg"
card_from_top  "$CARDS/refcat-amenities.png" "$SITES/landing/img/refcat.jpg"
card_from_top  "$CARDS/smartmove-hero.jpg"   "$SITES/landing/img/smartmove.jpg"

for pair in img/wepr.jpg img/refcat.jpg img/smartmove.jpg; do
	stamp_dims "$SITES/landing/index.html" "$pair" "$SITES/landing/$pair"
done

echo "→ refcat page"
mkdir -p "$SITES/refcat/css" "$SITES/refcat/img"
cp "$SITES/_shared/site.css" "$SITES/refcat/css/site.css"
sips --resampleWidth 1400 -s format png \
	"$CARDS/refcat-amenities.png" --out "$SITES/refcat/img/amenities.png" >/dev/null

echo "✓ built"
du -sh "$SITES"/landing "$SITES"/refcat | sed 's/^/    /'
