# Dashboard Design Notes

The frontend deliberately avoids a generic admin-template look in favor of
an "inspection-station instrument panel" identity, since the subject
(industrial machine-vision QA) has a real visual vocabulary to draw from.

**Palette** -- deep graphite background (`#14171A`) with a steel-blue
(`#5B8DBE`) and safety-amber (`#F2A93B`) accent pair, plus a dedicated
severity scale (blue/amber/red for low/medium/high) so severity is
color-coded consistently everywhere it appears (gauges, bounding boxes,
history dots, charts).

**Type** -- three roles, not one: Space Grotesk for headings (a technical
but characterful display face), Inter for body/UI text, and IBM Plex Mono
for every data readout (confidence %, coordinates, measurements, timestamps)
-- reinforcing the "instrument readout" feel and making numeric data visually
distinct from labels at a glance.

**Layout** -- the Inspect tab mirrors a two-sided inspection rig: an image
viewer on the left framed with corner reticle brackets (a machine-vision
targeting motif) and a readout panel on the right laid out as labeled gauge
cards, mirroring how a real inspection station HMI presents STATUS / DEFECT
TYPE / CONFIDENCE / SEVERITY as distinct instrument faces rather than a
single paragraph of text.

**Signature motif** -- an animated scan-line sweeps the image viewer while
an inspection is running, standing in for the camera/sensor "scanning" the
component, and doubling as the one deliberate animated flourish (everything
else is static, so this doesn't compete for attention). `prefers-reduced-motion`
disables it.

**Explainability view** -- toggles the image viewer between the raw image
(with a bounding box) and the highlighted overlay (Grad-CAM heatmap once
deep models are trained; a classical-CV region highlight otherwise), rather
than showing both at once, so the person can directly compare "what it saw"
against "why it flagged that."
