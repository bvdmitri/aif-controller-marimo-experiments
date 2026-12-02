// Layout helpers for the revision report.
#import "generated/changes.typ": changes

#let c-del = rgb("#f6caca")
#let c-ins = rgb("#c9ebc9")
#let c-box = luma(248)

#let setup(body) = {
  set document(title: "TRC-26-02745: reviewer concerns, new experiments and proposed changes")
  set page(paper: "a4", margin: (x: 1.9cm, top: 1.8cm, bottom: 1.8cm), numbering: "1")
  set text(font: "Libertinus Serif", size: 10pt, lang: "en")
  set par(justify: true, leading: 0.58em, spacing: 0.9em)
  show heading: set text(font: "Helvetica Neue", weight: "bold")
  show heading.where(level: 1): it => block(above: 1.3em, below: 0.7em, text(13pt, it))
  show heading.where(level: 2): it => block(above: 1.1em, below: 0.55em, text(10.5pt, it))
  show figure.caption: set text(size: 8.5pt)
  set figure(gap: 0.5em)
  show table: set text(size: 8pt)
  body
}

// Verdict tag: "supports", "partly", "change", "text"
#let tag(kind) = {
  let (col, label) = (
    supports: (rgb("#1b7f3b"), "SUPPORTS CLAIM"),
    partly: (rgb("#b26b00"), "PARTLY SUPPORTS"),
    change: (rgb("#b3261e"), "CLAIM MUST CHANGE"),
    text: (rgb("#2b5c9e"), "TEXT ONLY"),
    new: (rgb("#6a3d9a"), "NEW RESULT"),
  ).at(kind)
  box(fill: col, inset: (x: 4pt, y: 1.5pt), radius: 2pt, baseline: 1.5pt,
      text(font: "Helvetica Neue", size: 7pt, weight: "bold", fill: white, label))
}

// One reviewer concern: header with quote, then body.
#let concern(id, quote, verdict: none, body) = block(above: 1.2em, below: 0.6em)[
  #text(font: "Helvetica Neue", weight: "bold", size: 10.5pt)[#id]
  #h(0.4em) #if verdict != none { tag(verdict) }
  #block(inset: (left: 8pt), stroke: (left: 1.5pt + luma(190)), above: 0.4em, below: 0.6em,
    text(size: 9pt, style: "italic", fill: luma(60), quote))
  #body
]

#let field(name, body) = par(hanging-indent: 0pt)[*#name.* #body]

#let render(toks) = toks.map(t => {
  let (k, s) = t
  if k == "del" { highlight(fill: c-del, strike(stroke: 0.6pt + rgb("#9b1c1c"), s)) }
  else if k == "ins" { highlight(fill: c-ins, s) }
  else { s }
}).join()

#let show-change(id) = {
  let c = changes.at(id)
  block(breakable: false, above: 0.6em, below: 0.8em, width: 100%)[
    #text(font: "Helvetica Neue", size: 7.5pt, fill: luma(90))[#id #h(0.5em) #c.where]
    #v(-0.3em)
    #grid(columns: (1fr, 12pt, 1fr), gutter: 3pt,
      rect(width: 100%, fill: c-box, stroke: 0.4pt + luma(210), inset: 5pt,
           text(size: 8.5pt, render(c.old))),
      align(center + horizon, text(13pt, fill: luma(120))[→]),
      rect(width: 100%, fill: c-box, stroke: 0.4pt + luma(210), inset: 5pt,
           text(size: 8.5pt, render(c.new))))
    #if c.note != "" { v(-0.3em); text(size: 7.5pt, fill: luma(90), style: "italic", c.note) }
  ]
}
