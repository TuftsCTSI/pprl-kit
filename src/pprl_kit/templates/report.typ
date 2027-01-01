#set document(title: $title, author: "pprl")
#set page(paper: "us-letter", margin: 0.75in, numbering: "1 of 1")
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: false)
#show raw: set text(font: "DejaVu Sans Mono")
#show heading: set block(above: 1.6em, below: 0.8em)
#show heading.where(level: 1): set text(size: 18pt)
#show heading.where(level: 2): set text(size: 14pt)
#set table(
  stroke: (_, y) => (bottom: 0.5pt + luma(200)),
  inset: (x: 4pt, y: 5pt),
  align: (x, _) => if x == 0 { left + top } else { right + top },
)
#show table.cell.where(y: 0): strong
#show table: set text(size: 10pt)
#show table: it => block(breakable: false, it)

#let muted = rgb("#5c5c66")
#let warm = rgb("#8a4b00")
// Text from project.yml, such as a name or an email address, which may break
// after an @ or a dot, and anywhere in a long run of other characters, so
// that it never runs off the page. Each break is an empty box, which adds
// nothing to the text when it is copied.
#let wrapping(body) = {
  show regex("[^\\s@.]{21,}"): it => it.text.clusters().join(box())
  show regex("[@.]"): it => it + box()
  body
}
// A step's command, beside a section's plain title.
#let pprl-step(body) = text(fill: muted, weight: "regular", size: 0.8em, body)
#let code(body) = text(size: 0.9em, raw(body))
// How a count that was not received looks.
#let missing = text(fill: muted, style: "italic")[not received]
// A count from another participant's receipt, because its own was not received.
#let via(n) = [#n#super[‡]]
// A value outside the limit that its table's note gives.
#let flag(body) = text(fill: warm, weight: "bold", body)
// A note under a table.
#let fine(body) = block(above: 0.6em, text(size: 0.85em, fill: muted, body))
// A drawing in SVG, as wide as the text, or less if it would not fit on a page.
#let drawing(svg) = layout(size => {
  let tallest = 8in
  let full = image(bytes(svg), format: "svg", width: size.width)
  if measure(full).height <= tallest { full } else {
    align(center, image(bytes(svg), format: "svg", height: tallest))
  }
})
// The block of names and values that opens the report.
#let summary(..rows) = {
  set strong(delta: 0)
  show table.cell.where(x: 0): set text(weight: "bold")
  table(
    columns: (auto, 1fr),
    align: left + top,
    stroke: none,
    inset: (x: 0pt, y: 3pt),
    ..rows,
  )
}

= #wrapping($title)

#text(fill: muted)[Generated #$generated with pprl-kit #$release (code #code($code))]

This report contains exact counts and the project's hashing settings.

#summary(
  [Sites#h(1em)], $sites,
  [Receipts used#h(1em)], $used,
  [Not received#h(1em)], $not_received,
  $unused
)

$overview

#if $via_used {
  fine[#super[‡]: taken from another participant's receipt, because the receipt that holds it was not received.]
}

$sections

== Timeline

$timeline
