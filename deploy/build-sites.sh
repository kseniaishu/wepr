#!/usr/bin/env bash
#
# Assemble the two hand-written static sites on this box: the apex landing page
# and the refcat project page. The Smart Move demo is generated separately by
# export-smartmove.sh, because it is rendered from someone else's source.
#
# What this does that is worth knowing:
#
#   - Copies _shared/site.css into each site. Linking one copy across
#     subdomains would make every page wait on a second TLS handshake to a
#     different origin; a 6 KB duplicate is cheaper than that.
#   - Builds card images at 1200x675 anchored to the TOP of each source
#     screenshot. A centred crop of a full-page screenshot lands in the middle
#     of the page, which is never the part worth showing.
#   - Writes the real pixel dimensions back into the <img> tags, so the cards
#     reserve their space before the images arrive and the page does not jump.
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
SITES="$HERE/sites"
REFCAT_SRC="${REFCAT_SRC:-$HOME/github_projects/refcat}"

CARD_W=1200
CARD_H=675

# A 16:9 card cropped from the top of a source image.
card() {
	local src="$1" dest="$2" tmp
	tmp="$(mktemp -t card).png"
	sips --resampleWidth "$CARD_W" "$src" --out "$tmp" >/dev/null
	# Crop only if the resized image is taller than the card; a short source
	# would otherwise be padded, which sips does with black.
	local h
	h="$(sips -g pixelHeight "$tmp" | awk '/pixelHeight/{print $2}')"
	if (( h > CARD_H )); then
		sips -c "$CARD_H" "$CARD_W" --cropOffset 0 0 "$tmp" --out "$tmp" >/dev/null
	fi
	sips -s format jpeg -s formatOptions 72 "$tmp" --out "$dest" >/dev/null
	rm -f "$tmp"
}

# Rewrite width=/height= on the <img> whose src matches, to the file's real size.
stamp_dims() {
	local html="$1" src_attr="$2" img="$3" w h
	w="$(sips -g pixelWidth  "$img" | awk '/pixelWidth/{print $2}')"
	h="$(sips -g pixelHeight "$img" | awk '/pixelHeight/{print $2}')"
	SRC_ATTR="$src_attr" W="$w" H="$h" perl -pi -e '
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
card "$REPO/docs/images/ui-home.png"            "$SITES/landing/img/wepr.jpg"
card "$REFCAT_SRC/docs/images/amenities_500m.png" "$SITES/landing/img/refcat.jpg"

# The Smart Move card needs a screenshot of the exported demo. Until one is
# taken, fall back to the design's own hero image so the card is never broken.
if [[ ! -f "$SITES/landing/img/smartmove.jpg" ]]; then
	if [[ -f "$SITES/smartmove/assets/network-arcs.jpg" ]]; then
		card "$SITES/smartmove/assets/network-arcs.jpg" "$SITES/landing/img/smartmove.jpg"
	fi
fi

for pair in "img/wepr.jpg" "img/refcat.jpg" "img/smartmove.jpg"; do
	[[ -f "$SITES/landing/$pair" ]] && \
		stamp_dims "$SITES/landing/index.html" "$pair" "$SITES/landing/$pair"
done

echo "→ refcat page"
mkdir -p "$SITES/refcat/css" "$SITES/refcat/img"
cp "$SITES/_shared/site.css" "$SITES/refcat/css/site.css"
sips --resampleWidth 1400 -s format png \
	"$REFCAT_SRC/docs/images/amenities_500m.png" \
	--out "$SITES/refcat/img/amenities.png" >/dev/null

echo "✓ built"
du -sh "$SITES"/landing "$SITES"/refcat | sed 's/^/    /'
