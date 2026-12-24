---
version: alpha
name: FastVideo
description: Black, white and grey, with one orange that runs into yellow, drawn in dots.
colors:
  background: "#fafafa"
  background-dark: "#0c0d0f"
  primary: "#0a0a0a"
  orange: "#ff6b1a"
  signal: "#ffa30f"
  yellow: "#ffe03d"
  link: "#a84a00"
  link-dark: "#ffb23e"
typography:
  h1:
    fontFamily: Geist
    fontSize: 3.5rem
    fontWeight: 500
    lineHeight: 1.05
    letterSpacing: -0.045em
  h2:
    fontFamily: Geist
    fontSize: 1.75rem
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: -0.035em
  h3:
    fontFamily: Geist
    fontSize: 1.125rem
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: -0.015em
  body:
    fontFamily: Geist
    fontSize: 1rem
    fontWeight: 400
    lineHeight: 1.6
  note:
    fontFamily: Geist
    fontSize: 0.875rem
    fontWeight: 400
    lineHeight: 1.5
  code:
    fontFamily: Geist Mono
    fontSize: 0.875rem
rounded:
  media: 6px
  full: 999px
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.background}"
    rounded: "{rounded.full}"
  button-primary-hover:
    backgroundColor: "{colors.signal}"
    textColor: "{colors.primary}"
  link:
    backgroundColor: "{colors.background}"
    textColor: "{colors.link}"
  link-dark:
    backgroundColor: "{colors.background-dark}"
    textColor: "{colors.link-dark}"
---

# FastVideo design

How FastVideo looks and sounds, for people and coding agents. The
[brand guide](https://haoailab.com/FastVideo/design) shows the same rules with
pictures and logo downloads. The website's values are in
`docs-site/theme.css`; change them there and here together.

## Overview

A diffusion model starts from noise and settles into a picture. Our design does
the same: a quiet page in black, white and grey, and one bright thing on it made
of dots. If a page has two bright things, remove one.

## Colors

- **Orange, signal, yellow** are one colour in motion. Large fills use the whole
  run, `linear-gradient(90deg, orange, signal, yellow)`. Small marks and hover
  states use signal alone.
- **Primary**, a near-black ink, is the only text colour on any of the three.
- **Never set text in orange, signal or yellow on a light page.** Links that need
  colour use `link`, or `link-dark` on a dark page.
- No other accent colour. Charts use orange for FastVideo and grey for the rest.

## Typography

Geist for everything and Geist Mono for code, commands and file names. Two
weights: 400 for text, 500 for headings and buttons. Nothing smaller than 13
pixels.

## Layout

One centred column, 1200 pixels wide, divided by single hairlines. Cells share
their borders, so each line is drawn once. Space separates sections; there are no
shadows.

## Shapes

Buttons and filters are fully round. Media, code and portraits have 6 pixel
corners. Page sections have square corners.

## Motion

Motion shows something being made or something you touched. It stops when the
reader asks for reduced motion, and anything that runs longer than five seconds
has a pause button.

## Components

- **Logo:** a slanted F with four strokes behind it that thin out. Black or
  white. Keep it at 16 pixels tall or more, with clear space as wide as its stem.
  Do not straighten, outline or recolour it.
- **Project marks:** a letter with the same slant and strokes as the F.
- **Dots:** square, 3 pixels, six colours, placed by a 4 by 4 Bayer grid. They
  appear in four places only: in the picture at the top of the home page, along
  the bottom of a tile that holds a logo, on the cover of a post without one, and
  beside an author without a portrait.
- **Blog posts:** a title beside a picture whose edge leans like the F, then
  text up to 42rem wide with its contents on the left. Clips, charts and tables
  may be wider. Eight strokes, thin to wide, fill in as the post is read. The
  [writing guide](docs/contributing/blog.md) lists the tools a post can use.
- **Other people's logos:** one colour, black or white with the page. Never
  redraw one.
- **Pictures:** full-colour frames our models made, naming the model and the
  hardware. No stock photos.

## Do's and Don'ts

- Do write FastVideo as one word with a capital F and V.
- Do give a number with its GPU, its settings and a link to the test.
- Do lead with the strongest result we can prove, and name who uses it.
- Do use the field's terms: inference, distillation, quantization-aware training.
- Do keep it short, direct and professional. No jokes, asides or hedging.
- Don't write blazing, seamless or revolutionary.
- Don't use the logo to suggest that we made or endorse a project.
- Don't put words in the lower half of a blog cover. The title sits there.
